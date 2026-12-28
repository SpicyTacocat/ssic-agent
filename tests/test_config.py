import json

from ssic_agent.config import Settings


def test_ranker_uses_the_main_model_by_default():
    assert Settings(model_id="model-a").ranker_model_id == "model-a"


def test_ranker_model_can_be_set_separately():
    settings = Settings(model_id="model-a", ranker_model_id="model-b")

    assert settings.model_id == "model-a"
    assert settings.ranker_model_id == "model-b"


def test_as_dict_can_be_saved_as_json():
    settings = Settings(model_id="model-a", temperature=0.5)

    saved = json.loads(json.dumps(settings.as_dict()))

    assert saved["model_id"] == "model-a"
    assert saved["ranker_model_id"] == "model-a"
    assert saved["temperature"] == 0.5


def test_config_defaults_are_correct():
    settings = Settings()

    assert settings.use_rules is True
    assert settings.use_retry is True
    assert settings.temperature == 0.0
    assert settings.title_first is False
    assert settings.all_words is False