import textwrap
from paper_orchestra.parser import parse_input, ParsedInput


def test_parse_basic():
    md = textwrap.dedent("""
    ---
    venue: neurips
    title: My Paper
    ---

    # Idea Summary

    Core method description here.

    # Experimental Log

    ## Table 1

    | Method | Acc |
    | --- | --- |
    | ours | 0.9 |

    # Figures Info

    ## fig1: arch
    [conceptual] description
    """).strip()
    parsed = parse_input(md)
    assert isinstance(parsed, ParsedInput)
    assert parsed.venue == "neurips"
    assert parsed.title == "My Paper"
    assert "Core method" in parsed.idea_summary
    assert "Table 1" in parsed.experimental_log
    assert "fig1" in parsed.figures_info


def test_parse_missing_section_raises():
    import pytest
    md = "---\nvenue: neurips\n---\n\n# Idea Summary\n\nfoo"
    with pytest.raises(ValueError, match="Experimental Log"):
        parse_input(md)


def test_parse_malformed_yaml_raises():
    import pytest
    md = "---\n: invalid: yaml: [broken\n---\n\n# Idea Summary\nfoo\n# Experimental Log\nbar\n# Figures Info\nbaz"
    with pytest.raises(ValueError, match="invalid YAML"):
        parse_input(md)
