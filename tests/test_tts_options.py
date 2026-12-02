"""Per-engine voice settings: written in place to pod.yaml, validated."""
import shutil

import pytest
import yaml

from iris import paths
from iris.tts import options


@pytest.fixture()
def root(tmp_path):
    d = tmp_path / "pods/voice"
    d.mkdir(parents=True)
    shutil.copy(paths.REPO / "self_template/pods/voice/pod.yaml", d / "pod.yaml")
    return tmp_path


def test_set_number_and_comment_kept(root):
    assert options.set_option("zonos3", "temperature", 0.9, root)
    text = (root / "pods/voice/pod.yaml").read_text()
    assert yaml.safe_load(text)["tts"]["zonos3"]["temperature"] == 0.9
    assert "# cpu | gpu" in text
    assert not options.set_option("zonos3", "temperature", 0.9, root)


def test_set_text_and_null(root):
    options.set_option("phonon", "voice", "abc", root)
    assert yaml.safe_load((root / "pods/voice/pod.yaml").read_text())["tts"]["phonon"]["voice"] == "abc"
    options.set_option("phonon", "voice", "", root)
    assert yaml.safe_load((root / "pods/voice/pod.yaml").read_text())["tts"]["phonon"]["voice"] is None


def test_rejects_bad_values(root):
    with pytest.raises(ValueError):
        options.set_option("zonos3", "device", "tpu", root)
    with pytest.raises(ValueError):
        options.set_option("chatterbox", "temperature", 9, root)
    with pytest.raises(KeyError):
        options.set_option("kokoro", "nope", 1, root)


def test_voice_settings_are_lists_to_pick_from(root):
    from iris.config import Settings
    s = Settings.load(root) if hasattr(Settings, "load") else None
    rows = {r["key"]: r for r in options.describe(s, "zonos3", ["savannah en american f 1"])}
    assert rows["voice"]["choices"][0] and rows["voice"]["kind"] == "select"
    assert options.describe(s, "kokoro")[0]["kind"] == "mix"


def test_mix_validated(root):
    assert options.set_option("kokoro", "voice", "af_heart:70,bf_emma:30", root)
    with pytest.raises(ValueError):
        options.set_option("kokoro", "voice", "bad voice!", root)


def test_older_agent_without_the_engine_section(root):
    p = root / "pods/voice/pod.yaml"
    d = yaml.safe_load(p.read_text())
    del d["tts"]["zonos3"]
    p.write_text(yaml.safe_dump(d))
    assert options.set_option("zonos3", "temperature", 0.5, root)
    z = yaml.safe_load(p.read_text())["tts"]["zonos3"]
    assert z["temperature"] == 0.5 and z["device"] == "cpu"


def test_value_with_spaces_is_replaced_whole(root):
    p = root / "pods/voice/pod.yaml"
    p.write_text(p.read_text().replace('voice: "Savannah en American F 1" #', 'voice: savannah en american f 1 #'))
    options.set_option("zonos3", "voice", "british f 1 en announcer", root)
    options.set_option("zonos3", "voice", "thaddeus en announcervoice m 1", root)
    assert yaml.safe_load(p.read_text())["tts"]["zonos3"]["voice"] == "thaddeus en announcervoice m 1"
