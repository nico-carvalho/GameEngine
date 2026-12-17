import pytest

from rl.provenance import learning_schema
from rl.search_data import read_search_data


@pytest.mark.parametrize("line", ["null", "[]", "{}", '{"metadata": []}', "invalid"])
def test_malformed_record_reports_the_source_line(tmp_path, line):
    path = tmp_path / "test.jsonl"
    path.write_text("\n" + line, encoding="utf-8")
    with pytest.raises(ValueError, match=r"test.jsonl row 2"):
        read_search_data(path)


@pytest.mark.torch
@pytest.mark.parametrize(
    "field", ["rules_version", "action_codec_version", "observation_version", "game", "action_size"]
)
def test_schotten_checkpoint_rejects_incompatible_identity_before_model_creation(tmp_path, field):
    torch = pytest.importorskip("torch")
    from rl.schotten_totten_mlp import ACTION_SIZE, INPUT_SIZE, load_schotten_totten_policy_fn

    identity = learning_schema("schotten_totten")
    payload = {"learning_schema": identity, "input_size": INPUT_SIZE, "action_size": ACTION_SIZE}
    if field == "action_size":
        payload[field] += 1
    else:
        identity[field] = "odin" if field == "game" else 999
    file = tmp_path / "model.pt"
    torch.save(payload, file)
    with pytest.raises(ValueError, match="schema|action size"):
        load_schotten_totten_policy_fn(file)
