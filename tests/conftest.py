"""Shared pytest configuration for the StoryWeaver test suite.

Collection guards live next to the tests they protect: optional dependencies are
skipped inside the test module itself, so an absent package can never abort the
whole collection.
"""
