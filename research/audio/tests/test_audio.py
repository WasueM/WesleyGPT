# Wesley wrote this
# Run through the overlay, stacked on vision, so nanochat is his typed copy plus vision.py and audio.py:
#     python -m research.run vision+audio pytest -q <absolute path to this folder>
import io
import json
import shutil
import subprocess
import wave

import numpy as np
import pytest
import torch
from nanochat.audio import (
    AudioProjector,
    AudioStore,
    Ears,
    decode_audio,
    media_chat_doc,
    pack_media_rows,
    sentence,
    shuffle_within_clips,
    to_media_batch,
    with_media_slots,
    word_error_rate,
)
from nanochat.vision import Eyes

from nanochat import flash_attention
from nanochat.gpt import GPT, GPTConfig

AUDIO_DIM, N_EMBD, BOS, STACK = 6, 32, 0, 2
GRID, VISION_DIM = 4, 8
TOKENS_PER_IMAGE = (GRID // 2) ** 2


@pytest.fixture(autouse=True)
def cpu_attention(monkeypatch):
    # these tensors live on the CPU, but on a CUDA machine nanochat picks Flash Attention 3, which has no CPU kernel
    monkeypatch.setattr(flash_attention, "USE_FA3", False)


def tiny_model():
    torch.manual_seed(0)
    model = GPT(GPTConfig(sequence_len=64, vocab_size=64, n_layer=2, n_head=2, n_kv_head=2, n_embd=N_EMBD))
    model.init_weights()
    with torch.no_grad():  # a fresh model zeroes its output projections, so no token sees another yet
        for weight in model.transformer.h.parameters():
            weight.normal_(0, 0.1)
    return model


def test_attaching_ears_leaves_text_only_logits_bit_identical():
    model = tiny_model()
    text = torch.randint(1, 64, (2, 20))
    before = model(text)
    Ears(model, AUDIO_DIM, STACK)
    assert torch.equal(before, model(text))


def test_the_token_id_under_a_clip_has_no_effect():
    model = tiny_model()
    ears = Ears(model, AUDIO_DIM, STACK)
    ids = torch.randint(1, 64, (1, 12))
    mask = torch.zeros_like(ids, dtype=torch.bool)
    mask[0, 2:5] = True
    frames = torch.randn(3 * STACK, AUDIO_DIM)
    other = ids.clone()
    other[mask] = 7
    with ears.hearing(mask, frames):
        a = model(ids)
    with ears.hearing(mask, frames):
        b = model(other)
    assert torch.allclose(a, b)


def test_eyes_and_ears_together_each_fill_their_own_positions():
    model = tiny_model()
    eyes, ears = Eyes(model, VISION_DIM, GRID), Ears(model, AUDIO_DIM, STACK)
    ids = torch.randint(1, 64, (1, 14))
    image = torch.zeros_like(ids, dtype=torch.bool)
    image[0, 1:1 + TOKENS_PER_IMAGE] = True
    audio = torch.zeros_like(ids, dtype=torch.bool)
    audio[0, 5:8] = True
    picture, clip = torch.randn(1, GRID * GRID, VISION_DIM), torch.randn(3 * STACK, AUDIO_DIM)

    def last(picture, clip):
        with eyes.seeing(image, picture), ears.hearing(audio, clip):
            return model(ids)[0, -1]

    both = last(picture, clip)
    assert not torch.allclose(both, last(torch.randn_like(picture), clip)), "the image no longer matters"
    assert not torch.allclose(both, last(picture, torch.randn_like(clip))), "the clip no longer matters"


def test_projector_stacks_each_pair_of_frames_into_one_token():
    torch.manual_seed(0)
    projector = AudioProjector(AUDIO_DIM, N_EMBD, STACK)
    frames = torch.randn(4 * STACK, AUDIO_DIM)
    poked = frames.clone()
    poked[3] += 1.0  # frame 3 belongs to token 1
    a, b = projector(frames), projector(poked)
    assert a.shape == (4, N_EMBD)
    assert [i for i in range(4) if not torch.allclose(a[i], b[i])] == [1]


USER_START = 50


def a_chat(answer):
    # bos, user_start, question, user_end, assistant_start, answer..., assistant_end
    ids = [BOS, USER_START, 41, 42, 51, *answer, 53]
    return ids, [0, 0, 0, 0, 0] + [1] * (len(answer) + 1)


def test_a_chat_puts_its_image_then_its_clip_at_the_start_of_the_first_user_turn():
    doc = media_chat_doc(*a_chat([43]), USER_START, [("image", 7, TOKENS_PER_IMAGE), ("audio", 3, 2)])
    row, = pack_media_rows([doc], row_len=20, bos_id=BOS)
    assert row["ids"][:2] == [BOS, USER_START]
    assert row["masks"]["image"][2:6] == [True] * 4 and not any(row["masks"]["image"][6:])
    assert row["masks"]["audio"][6:8] == [True] * 2 and sum(row["masks"]["audio"]) == 2
    assert row["ids"][8:13] == [41, 42, 51, 43, 53]
    idx, targets, masks, media = to_media_batch([row], "cpu")
    assert [t for t in targets[0].tolist() if t != -1] == [43, 53]
    assert media == {"image": [7], "audio": [3]}
    assert masks["audio"].shape == idx.shape == (1, 19)


def test_packing_keeps_each_document_whole_and_text_rows_have_no_media():
    clip = media_chat_doc(*a_chat([43, 44]), USER_START, [("audio", 0, 5)])  # 8 ids + 5 slots = 13
    text = media_chat_doc([BOS, 5, 6, 7], [0, 1, 1, 1], USER_START, [])
    rows = list(pack_media_rows([clip, text, clip], row_len=18, bos_id=BOS))
    assert [len(row["ids"]) for row in rows] == [18, 18]
    assert [row["media"]["audio"] for row in rows] == [[0], [0]]
    _, targets, _, _ = to_media_batch(rows[:1], "cpu")
    assert targets[0, 13:16].tolist() == [5, 6, 7]  # the text document right after the clip trains on every token


def test_a_clip_that_would_be_cut_by_the_row_end_is_refused():
    doc = media_chat_doc(*a_chat([43]), USER_START, [("audio", 0, 30)])
    with pytest.raises(AssertionError, match="slots"):
        list(pack_media_rows([doc], row_len=20, bos_id=BOS))


def test_media_slots_for_chat_go_before_each_marked_position():
    ids, masks = with_media_slots([1, 2, 3, 4], [(1, "image", 2), (1, "audio", 1), (3, "audio", 2)], bos_id=BOS)
    assert ids == [1, BOS, BOS, BOS, 2, 3, BOS, BOS, 4]
    assert masks["image"] == [False, True, True, False, False, False, False, False, False]
    assert masks["audio"] == [False, False, False, True, False, False, True, True, False]


def write_store(folder, clips_per_shard, frames=4):
    folder.mkdir()
    (folder / "info.json").write_text(json.dumps({"dataset": "d", "audio_dim": AUDIO_DIM, "stack": STACK}))
    np.save(folder / "silence.npy", np.zeros((16, AUDIO_DIM), np.float16))
    for shard, n in enumerate(clips_per_shard):
        np.save(folder / f"feats_{shard:05d}.npy", np.arange(n * frames * AUDIO_DIM, dtype=np.float16).reshape(n * frames, AUDIO_DIM))
        clips = [{"start": c * frames, "frames": frames, "turns": [{"user": "q", "assistant": f"{folder.name}{shard}"}]} for c in range(n)]
        (folder / f"clips_{shard:05d}.json").write_text(json.dumps(clips))


def test_audio_store_holds_out_the_last_file_and_gathers_clips_in_order(tmp_path):
    write_store(tmp_path / "speech", (3, 2))
    write_store(tmp_path / "sounds", (2, 1))
    store = AudioStore([tmp_path / "speech", tmp_path / "sounds"])
    assert len(store.train) == 5 and len(store.val) == 3
    assert {store.texts[i][0]["assistant"] for i in store.val} == {"speech1", "sounds1"}
    frames, lengths = store.gather([1, 0], "cpu")
    assert lengths == [4, 4] and frames.shape == (8, AUDIO_DIM)
    assert frames[0, 0].item() == 4 * AUDIO_DIM and frames[4, 0].item() == 0  # clip 1 first, as asked
    assert store.silence(lengths, "cpu").shape == (8, AUDIO_DIM)
    assert store.tokens(0) == 2


def test_time_shuffle_moves_tokens_only_within_their_own_clip():
    frames = torch.arange(12).float().repeat_interleave(STACK).unsqueeze(1)  # 12 tokens, each 2 identical frames
    shuffled = shuffle_within_clips(frames, [8, 16], STACK)
    assert sorted(shuffled[:8, 0].tolist()) == sorted(frames[:8, 0].tolist())
    assert not torch.equal(shuffled, frames)
    assert torch.equal(shuffled.view(-1, STACK)[:, 0], shuffled.view(-1, STACK)[:, 1]), "a token's frames were split"


def test_librispeech_capitals_become_a_sentence():
    assert sentence("CHAPTER SIXTEEN I MIGHT HAVE TOLD YOU") == "Chapter sixteen I might have told you."


def test_word_error_rate_counts_edits_per_reference_word_ignoring_case_and_punctuation():
    assert word_error_rate("the cat sat", "The cat sat.") == 0.0
    assert word_error_rate("the cat sat", "the dog sat") == pytest.approx(1 / 3)
    assert word_error_rate("the cat sat", "the cat") == pytest.approx(1 / 3)
    assert word_error_rate("a b", "a x b y") == pytest.approx(1.0)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg decodes every format the chat accepts")
def test_decode_audio_returns_16khz_mono_from_any_rate_and_channel_count():
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(2), w.setsampwidth(2), w.setframerate(48000)
        w.writeframes((np.ones((48000, 2)) * 1000).astype(np.int16).tobytes())
    samples = decode_audio(buffer.getvalue())
    assert samples.dtype == np.float32 and samples.ndim == 1
    assert abs(len(samples) - 16000) < 50


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg decodes every format the chat accepts")
def test_decode_audio_says_plainly_when_the_bytes_are_not_audio():
    with pytest.raises(ValueError, match="ffmpeg could not read"):
        decode_audio(b"not audio at all")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg decodes every format the chat accepts")
def test_decode_audio_reads_an_m4a_voice_memo_from_its_path(tmp_path):
    # an .m4a keeps its index at the end of the file, so ffmpeg cannot read one through a pipe
    memo = tmp_path / "memo.m4a"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=2", "-c:a", "aac", str(memo)], check=True)
    samples = decode_audio(memo)
    assert abs(len(samples) - 2 * 16000) < 2000


def test_a_training_log_reads_back_as_curves():
    from nanochat.audio import read_run_log
    log = """stage2: 30720 training clips (100.3 h), 1280 held out
step 00000 | held-out text loss 1.6413 (+0.00% vs start) | held-out image loss 0.8848 (+0.00% vs start) | VIG +0.4128 | audio loss real 2.2079 silence 5.6112 shuffled 5.4142 | from the sound +3.4033, from its order +3.2063
    clip 19456: asked 'Transcribe this audio.', model says 'step 00010 | loss 9.9'
step 00000 | loss 1.3359 | 4,658 tok/s | 0.2 min
step 00010 | loss 1.2000 | 12,000 tok/s | 1.0 min
step 00050 | held-out text loss 1.7675 (+7.69% vs start) | audio loss real 0.9495 silence 6.1111 shuffled 5.7000 | from the sound +5.1616, from its order +4.7505
WER 17.9% over 500 clips, 10665 words ('Transcribe this audio.')
"""
    run = read_run_log(log)
    assert run["train"] == [(0, 1.3359), (10, 1.2)]
    assert run["eval"][0] == {"step": 0, "text": 1.6413, "image": 0.8848, "audio": 2.2079, "silence": 5.6112}
    assert run["eval"][1] == {"step": 50, "text": 1.7675, "image": None, "audio": 0.9495, "silence": 6.1111}
    assert run["wer"] == 17.9


def test_a_clip_is_known_by_its_answer_not_the_prompt_picked_for_it(tmp_path):
    import json

    import numpy as np
    from nanochat.audio import AudioStore
    folder = tmp_path / "clips"
    folder.mkdir()
    (folder / "info.json").write_text(json.dumps({"dataset": "d", "audio_dim": 2, "stack": 2}))
    np.save(folder / "silence.npy", np.zeros((4, 2), np.float32))
    for shard in range(2):
        np.save(folder / f"feats_{shard:05d}.npy", np.zeros((8, 2), np.float16))
        clips = [{"start": 0, "frames": 4, "turns": [{"user": "Transcribe this audio.", "assistant": "Hello there."}]},
                 {"start": 4, "frames": 4, "turns": [{"user": "What does the speaker say?", "assistant": "Hello there."}]}]
        (folder / f"clips_{shard:05d}.json").write_text(json.dumps(clips))
    store = AudioStore([folder])
    assert len(set(store.ids)) == 1
