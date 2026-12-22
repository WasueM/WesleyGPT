# Wesley wrote this
"""models.json: the served family, and the checks read_model_specs makes on it."""
import json

import pytest

from wesleygpt.runtime import DEFAULT_MODELS_FILE, read_model_specs


def write(tmp_path, specs):
    path = tmp_path / "models.json"
    path.write_text(json.dumps(specs))
    return path


def spec(id_, **extra):
    return {"id": id_, "summary": "", "description": "", "source": "sft", "model_tag": "d12", "step": 1, **extra}


def test_an_alias_may_not_shadow_a_real_model_id(tmp_path):
    with pytest.raises(ValueError, match="wesleygpt-b"):
        read_model_specs(write(tmp_path, [spec("wesleygpt-a", aliases=["wesleygpt-b"]), spec("wesleygpt-b")]))


def test_an_unknown_mode_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="mode"):
        read_model_specs(write(tmp_path, [spec("wesleygpt-a", mode="telepathy")]))


def test_the_old_chat_id_still_resolves_to_the_identity_model():
    specs = read_model_specs(DEFAULT_MODELS_FILE)
    owner = [s["id"] for s in specs if "wesleygpt-d12-chat" in s.get("aliases", [])]
    assert owner == ["wesleygpt-d12-identity"]


def test_a_spec_without_a_summary_is_rejected(tmp_path):
    bare = spec("wesleygpt-a")
    del bare["summary"]
    with pytest.raises(ValueError, match="summary"):
        read_model_specs(write(tmp_path, [bare]))


def test_every_served_summary_is_a_short_phrase():
    # The picker shows the summary on one line; the full description sits behind an info button.
    long = {s["id"]: s["summary"] for s in read_model_specs(DEFAULT_MODELS_FILE) if not 0 < len(s["summary"]) <= 40}
    assert long == {}


def test_a_release_spec_needs_no_checkpoint_fields(tmp_path):
    # A release folder carries its own weights and tokenizer, so there is no source/tag/step.
    release = {"id": "wesleygpt-a", "summary": "", "description": "", "release": "Wasue/X"}
    assert read_model_specs(write(tmp_path, [release]))[0]["release"] == "Wasue/X"


def test_a_checkpoint_spec_without_a_step_is_still_rejected(tmp_path):
    bare = spec("wesleygpt-a")
    del bare["step"]
    with pytest.raises(ValueError, match="step"):
        read_model_specs(write(tmp_path, [bare]))


def test_an_unknown_group_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="group"):
        read_model_specs(write(tmp_path, [spec("wesleygpt-a", group="secret")]))


def test_the_hand_typed_model_is_served_from_its_release_in_the_wesley_written_group():
    specs = {s["id"]: s for s in read_model_specs(DEFAULT_MODELS_FILE)}
    written = specs["wesleygpt-written-d12-base"]
    assert (written["group"], written["release"], written["mode"]) == (
        "wesley-written", "Wasue/WesleyGPT-Written-Base", "completion")
    # The default (first) model stays a chat model: a base model only continues text.
    assert next(iter(specs.values())).get("mode", "chat") == "chat"
