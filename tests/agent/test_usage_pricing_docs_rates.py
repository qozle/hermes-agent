"""Local commit #46: every Claude model this install runs is priced from Anthropic's pricing page.

Rates per million tokens as published on https://platform.claude.com/docs/en/about-claude/pricing
(read 2026-11-28): base input, output, cache hit, 5-minute cache write. Claude Fable 5.1 had no row
and was priced from the provider models API instead (2026-11-28: $795.78 vs $799.41 over 14 days).
"""
from decimal import Decimal

import pytest

from agent.usage_pricing import CanonicalUsage, estimate_usage_cost, get_pricing_entry

PAGE = {
    "claude-opus-5-5": ("4", "20", "0.20", "5"),
    "claude-opus-5": ("5", "25", "0.50", "6.25"),
    "claude-sonnet-5": ("2", "10", "0.20", "2.50"),
    "claude-fable-5-1": ("10", "50", "0.25", "12.50"),
    "claude-fable-5-2": ("8", "40", "0.20", "10"),
}


@pytest.mark.parametrize("model", sorted(PAGE))
def test_rates_match_the_anthropic_pricing_page(model):
    entry = get_pricing_entry(model, provider="anthropic", base_url="https://api.anthropic.com")
    assert entry is not None and entry.source == "official_docs_snapshot"
    got = (entry.input_cost_per_million, entry.output_cost_per_million,
           entry.cache_read_cost_per_million, entry.cache_write_cost_per_million)
    assert got == tuple(Decimal(x) for x in PAGE[model])


def test_one_million_of_each_token_kind_on_fable_5_1():
    usage = CanonicalUsage(input_tokens=1_000_000, output_tokens=1_000_000,
                           cache_read_tokens=1_000_000, cache_write_tokens=1_000_000)
    cost = estimate_usage_cost("claude-fable-5-1", usage, provider="anthropic",
                               base_url="https://api.anthropic.com")
    assert cost.amount_usd == Decimal("72.75")
    assert cost.source == "official_docs_snapshot"
