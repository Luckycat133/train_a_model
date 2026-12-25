import importlib
import sys


def test_config_validator_fallback_without_pydantic(monkeypatch):
    """Verify ConfigValidator fallback schema when pydantic is absent."""
    saved_pydantic = sys.modules.get("pydantic")
    saved_schema = sys.modules.get("src.config.schema")
    saved_validator = sys.modules.get("src.config.validator")

    monkeypatch.setitem(sys.modules, "pydantic", None)
    monkeypatch.setitem(sys.modules, "src.config.schema", None)
    sys.modules.pop("src.config.validator", None)

    try:
        validator_mod = importlib.import_module("src.config.validator")
        assert validator_mod.HAS_PYDANTIC is False

        validator = validator_mod.ConfigValidator(strict=True)
        ok, cfg, errors = validator.validate_with_schema({"model": {"d_model": True}})
        assert ok is False
        assert cfg is None
        assert any("d_model" in e for e in errors)

        ok2, cfg2, errors2 = validator.validate_with_schema(
            {"experiment_name": "fallback_exp", "model": {"d_model": 256}}
        )
        assert ok2 is True
        assert errors2 == []
        assert cfg2 is not None
        assert cfg2.model.d_model == 256
        trainer_kwargs = cfg2.to_trainer_kwargs()
        assert trainer_kwargs["context_length"] == cfg2.training.context_length
        assert trainer_kwargs["batch_size"] == cfg2.training.batch_size
        assert trainer_kwargs["tokenizer_path"] == "tokenizer.json"
        assert cfg2.to_model_kwargs()["d_model"] == 256
    finally:
        for key, mod in (
            ("pydantic", saved_pydantic),
            ("src.config.schema", saved_schema),
            ("src.config.validator", saved_validator),
        ):
            if mod is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = mod
