# provider-linkage-guard: asserts-absence -- these tests name a provider credential and host only to prove the Director never reads the one or dials the other.
"""The Director and its retro judge never egress straight to a provider.

Moved out of ``test_director.py`` (alpha-engine-config-I15441) so the
provider-linkage guard's asserts-absence marker covers these tests and nothing
else: each one plants a provider credential or a provider route and asserts it
is refused, never read, or never reached.
"""

import pytest

from tests.test_director import _CARD, _FakeLLM


class TestRetroJudgeNeverEgressesDirect:
    """The retro judge's leak and route guards (formerly in ``TestRetro``)."""

    def test_grade_prior_plan_injected_llm_never_touches_real_secrets(self, monkeypatch):
        """Test-hygiene guard (bit a previous integration): the llm= injection
        point must short-circuit _default_llm() entirely, so an ambient
        OPENROUTER_API_KEY sitting in the CI environment (as this repo's own
        runner may have) can never leak into a hermetic test path. Simulates
        the leak by setting a fake key AND making krepis.secrets.get_secret
        raise if it's ever called."""
        monkeypatch.setenv("OPENROUTER_API_KEY", "leaked-ambient-key")
        import krepis.secrets as ks

        def _must_not_be_called(*a, **kw):
            raise AssertionError(
                "krepis.secrets.get_secret must not be called when llm= is injected"
            )
        monkeypatch.setattr(ks, "get_secret", _must_not_be_called)

        from director.retro import grade_prior_plan
        from director.schema import RetroGrade
        g = RetroGrade(prior_run_date="", grounding=80, calibration=55, actionability=70)
        out = grade_prior_plan({"run_date": "2026-05-23"}, _CARD, llm=_FakeLLM(g))
        assert out.calibration == 55

    def test_default_llm_resolves_the_group_through_the_router_not_a_pinned_model(self, monkeypatch):
        """_default_llm() resolves a GROUP through krepis.router and takes the
        model/provider/endpoint from the returned route.

        The regression this guards (I6562): it used to build
        `ModelSpec(provider="openrouter", model=<literal>)` at this call site
        and egress straight past the authenticated edge. `provider` must now be
        whatever the registry says for the proxy route — never the string
        "openrouter" chosen here."""
        monkeypatch.delenv("RETRO_JUDGE_GROUP", raising=False)
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        import krepis.secrets as ks
        monkeypatch.setattr(ks, "get_secret", lambda name, **kw: "test-key")

        # The resolver is faked rather than driven against the real registry:
        # `LLM_MODEL_REGISTRY.yaml` lives in the PRIVATE alpha-engine-config
        # repo, so a test that resolves for real passes on a laptop that
        # happens to have that checkout and fails in CI and in the built image
        # — an ambient-environment dependency, not a test. What is under test
        # here is this module's CONSUMPTION of the route, which is where the
        # bug was.
        seen = {}

        def _fake_resolve(group, **kw):
            from krepis.llm_config import ModelSpec
            seen["group"] = group
            seen["kw"] = kw
            spec = ModelSpec(
                provider="litellm_proxy",
                model="high-deepseek-v4-pro-max",
                max_tokens=8192,
                base_url="http://127.0.0.1:8980",
            )
            return spec, {
                "route": "litellm_proxy",
                "deployment_id": "high-deepseek-v4-pro-max",
                "provider": "litellm",
                "registry_id": "litellm:group:high",
                "primary_model": "deepseek-v4-pro-max",
                "primary_registry_id": "deepseek-v4-pro-max",
                "api_base_url": "http://127.0.0.1:8980",
                "auth_token_type": "placeholder",
                "skipped_entries": [],
                "exec_context": "lambda",
            }

        import krepis.router as KR
        monkeypatch.setattr(KR, "resolve_group_spec", _fake_resolve)

        from director.retro import _KrepisStructuredJudge, _default_llm
        llm = _default_llm()
        assert isinstance(llm, _KrepisStructuredJudge)

        # It asks for a GROUP, and says only where it runs — nothing else about
        # routing (model-router-policy §2 layer 5, R29).
        assert seen["group"] == "high"
        assert seen["kw"]["wire"] == "openai"
        assert seen["kw"]["exec_context"] == "lambda"

        assert llm._judge_group == "high"
        # Taken from the ROUTE, not hardcoded at this call site.
        assert llm._judge_model == "high-deepseek-v4-pro-max"
        assert llm._client.spec.provider != "openrouter"
        # max_tokens comes from the registry entry, not pinned here (it was 2000).
        assert llm._client.spec.max_tokens == 8192

    def test_default_llm_refuses_a_route_that_skips_the_proxy(self, monkeypatch):
        """From a Lambda the only conformant route is `litellm_proxy`
        (model-router-policy R26). The judge shares the plan call's guard —
        this is the assertion that existed in agent.py and never reached
        retro.py, which is how the bypass survived (engagement §5)."""
        import pytest
        import director.retro as R

        monkeypatch.delenv("RETRO_JUDGE_GROUP", raising=False)
        monkeypatch.setattr(R, "DIRECTOR_EXEC_CONTEXT", "lambda")

        def _fake_resolve(group, **kw):
            from krepis.llm_config import ModelSpec
            spec = ModelSpec(provider="openrouter", model="whatever", max_tokens=2000)
            return spec, {"route": "direct", "deployment_id": "whatever",
                          "provider": "openrouter", "api_base_url": "https://openrouter.ai",
                          "auth_token_type": "api_key", "skipped_entries": []}

        import krepis.router as KR
        monkeypatch.setattr(KR, "resolve_group_spec", _fake_resolve)
        with pytest.raises(RuntimeError, match="model-router-policy R26"):
            R._default_llm()


class TestDirectorRoutesThroughTheProxyNoExceptions:
    """From a Lambda the Director routes through the LiteLLM proxy or it does not run.

    Brian, 2026-08-03: "director should be using the krepis router, ultra
    complexity. no exceptions."

    The reason this is a RUNTIME guard and not only a CI assertion: every time
    this has failed in production, the code was correct and the artifact it read
    was not. `exclude_route="litellm_proxy"` in this module; then a hand-published
    S3 registry copy with no `reachable_from`, which krepis read as universal
    reachability; then a krepis health probe that spoke plain HTTP at the
    router's TLS edge and declared it unreachable. Each produced the same
    symptom — a paid `ultra` call to openrouter.ai, DLP-unscanned, logging a
    healthy route (alpha-engine-config-I6183, model-router-policy R26).
    """

    @staticmethod
    def _route(route_name, **over):
        base = {
            "schema_version": 2,
            "route": route_name,
            "provider": "openrouter" if route_name == "openrouter" else "litellm",
            "deployment_id": "z-ai/glm-5.2" if route_name == "openrouter" else "ultra",
            "api_base_url": ("https://openrouter.ai/api" if route_name == "openrouter"
                             else "https://router.nousergon.ai:8443"),
            "auth_token_type": ("openrouter_key" if route_name == "openrouter"
                                else "litellm_master_key"),
            "params": {"max_tokens": 16384},
            "skipped_entries": [],
        }
        base.update(over)
        return base

    def test_openrouter_from_a_lambda_raises(self):
        from director import agent as A
        with pytest.raises(RuntimeError) as exc:
            A._assert_routed_through_the_proxy(self._route("openrouter"))
        msg = str(exc.value)
        # The message has to be diagnosable on its own: which route, and enough
        # to tell "stale registry" from "resolver skipped the proxy".
        assert "openrouter" in msg
        assert "litellm_proxy" in msg
        assert "openrouter.ai" in msg

    def test_egress_proxy_from_a_lambda_also_raises(self):
        """Not an openrouter-specific block — 127.0.0.1:8990 does not exist here."""
        from director import agent as A
        with pytest.raises(RuntimeError):
            A._assert_routed_through_the_proxy(
                self._route("egress_proxy", api_base_url="http://127.0.0.1:8990"))

    def test_litellm_proxy_from_a_lambda_passes(self):
        from director import agent as A
        A._assert_routed_through_the_proxy(self._route("litellm_proxy"))

    def test_a_direct_route_is_legitimate_off_lambda(self, monkeypatch):
        """On the laptop or the box the egress proxy is on loopback (R27d)."""
        from director import agent as A
        monkeypatch.setattr(A, "DIRECTOR_EXEC_CONTEXT", "laptop")
        A._assert_routed_through_the_proxy(self._route("openrouter"))

    def test_the_guard_is_wired_into_default_llm(self, monkeypatch):
        """The load-bearing case: assert the SHIPPED path, not the helper.

        A guard that exists and is never called is the failure mode this whole
        arc is made of.
        """
        from director import agent as A
        import krepis.router as kr
        monkeypatch.setattr(
            kr, "resolve_group_structured",
            lambda *a, **kw: TestDirectorRoutesThroughTheProxyNoExceptions._route("openrouter"))
        with pytest.raises(RuntimeError, match="litellm_proxy"):
            A._default_llm()
