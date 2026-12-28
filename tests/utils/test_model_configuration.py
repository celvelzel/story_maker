"""The model settings are resolved as one group.

The address says which provider is being called, so the credential and
the model name have to come from the same group.  Borrowing the model
name of one group for the address of another makes the provider answer
404 for a model it does not have, and the error does not name the
setting that is wrong.

The credential rule is stricter: a credential that is pinned to another
address is never sent to this one.
"""
from src.utils.api_client import resolve_api_target


class _Settings:
    """The subset of the settings the resolver reads."""

    def __init__(self, **values):
        self.OPENAI_API_KEY = values.get("OPENAI_API_KEY", "")
        self.OPENAI_BASE_URL = values.get("OPENAI_BASE_URL", "")
        self.OPENAI_MODEL = values.get("OPENAI_MODEL", "mimo-v2-flash")
        self.MIMO_API_KEY = values.get("MIMO_API_KEY", "")
        self.MIMO_BASE_URL = values.get("MIMO_BASE_URL", "")
        self.MIMO_MODEL = values.get("MIMO_MODEL", "mimo-v2-flash")


def test_only_the_openai_settings_are_used_when_they_are_the_only_ones():
    target = resolve_api_target(_Settings(
        OPENAI_API_KEY="gateway-key",
        OPENAI_BASE_URL="http://127.0.0.1:3425/v1",
        OPENAI_MODEL="auto/minimax-m3.1-flash",
    ))
    assert target.group == "openai"
    assert target.base_url == "http://127.0.0.1:3425/v1"
    assert target.api_key == "gateway-key"
    assert target.model == "auto/minimax-m3.1-flash"


def test_the_mimo_group_is_used_when_its_address_is_set():
    target = resolve_api_target(_Settings(
        OPENAI_API_KEY="openai-key",
        OPENAI_BASE_URL="http://127.0.0.1:3425/v1",
        OPENAI_MODEL="auto/minimax-m3.1-flash",
        MIMO_API_KEY="mimo-key",
        MIMO_BASE_URL="https://api.xiaomimimo.com/v1",
        MIMO_MODEL="mimo-v2-flash",
    ))
    assert target.group == "mimo"
    assert target.base_url == "https://api.xiaomimimo.com/v1"
    assert target.api_key == "mimo-key"
    assert target.model == "mimo-v2-flash"


def test_a_credential_pinned_to_another_address_is_not_sent_here():
    target = resolve_api_target(_Settings(
        OPENAI_API_KEY="openai-key",
        OPENAI_BASE_URL="http://127.0.0.1:3425/v1",
        MIMO_API_KEY="mimo-key",
        MIMO_BASE_URL="https://api.xiaomimimo.com/v1",
    ))
    # The Mimo group is in use, so its own address and credential are
    # the ones that are used.
    assert target.group == "mimo"
    assert target.base_url == "https://api.xiaomimimo.com/v1"
    assert target.api_key == "mimo-key"

    other = resolve_api_target(_Settings(
        OPENAI_API_KEY="openai-key",
        OPENAI_BASE_URL="http://127.0.0.1:3425/v1",
        MIMO_API_KEY="mimo-key",
    ))
    # The Mimo group is still in use.  It has no address of its own, so
    # the address may come from the other group, but the credential
    # stays with the group it belongs to.
    assert other.group == "mimo"
    assert other.base_url == "http://127.0.0.1:3425/v1"
    assert other.api_key == "mimo-key"


def test_a_mimo_credential_never_reaches_the_openai_address():
    target = resolve_api_target(_Settings(
        OPENAI_BASE_URL="http://127.0.0.1:3425/v1",
        OPENAI_MODEL="auto/minimax-m3.1-flash",
        MIMO_API_KEY="mimo-key",
        MIMO_BASE_URL="https://api.xiaomimimo.com/v1",
    ))
    # The Mimo group is in use, so the OpenAI address and credential are
    # not used at all.
    assert target.group == "mimo"
    assert target.api_key == "mimo-key"


def test_an_openai_credential_never_reaches_a_mimo_address():
    target = resolve_api_target(_Settings(
        OPENAI_API_KEY="openai-key",
        OPENAI_BASE_URL="http://127.0.0.1:3425/v1",
        MIMO_BASE_URL="https://api.xiaomimimo.com/v1",
    ))
    # The Mimo address is in use but the Mimo group has no credential,
    # so nothing is sent there.
    assert target.group == "mimo"
    assert target.base_url == "https://api.xiaomimimo.com/v1"
    assert target.api_key == ""


def test_a_mimo_credential_without_any_address_keeps_the_mimo_group():
    target = resolve_api_target(_Settings(
        MIMO_API_KEY="mimo-key",
        MIMO_MODEL="mimo-v2-flash",
    ))
    assert target.group == "mimo"
    assert target.base_url == ""
    assert target.api_key == "mimo-key"
    assert target.model == "mimo-v2-flash"


def test_the_model_name_of_the_group_in_use_is_the_one_asked_for():
    target = resolve_api_target(_Settings(
        OPENAI_BASE_URL="http://127.0.0.1:3425/v1",
        OPENAI_MODEL="auto/deepseek-v4.1-flash",
        MIMO_MODEL="mimo-v2-flash",
    ))
    assert target.model == "auto/deepseek-v4.1-flash"


def test_the_resolved_target_names_its_group_and_never_its_credential():
    target = resolve_api_target(_Settings(
        OPENAI_API_KEY="super-secret",
        OPENAI_BASE_URL="http://127.0.0.1:3425/v1",
    ))
    assert target.group == "openai"
    assert "super-secret" not in f"{target.group} {target.base_url} {target.model}"
