"""The universe is a plain list of symbols with no hidden structure."""

from causal.universe import NON_SINGLE_NAME, SECTORS, UNIVERSE, UNRESOLVED, single_names


def test_no_duplicates():
    assert len(UNIVERSE) == len(set(UNIVERSE))


def test_symbols_are_plausible():
    for symbol in UNIVERSE:
        assert symbol.isupper(), symbol
        assert symbol.isalpha(), symbol
        assert 1 <= len(symbol) <= 5, symbol


def test_sectors_partition_the_universe():
    """Every symbol in exactly one sector, and no sector invents a symbol."""
    flat = [s for group in SECTORS.values() for s in group]
    assert len(flat) == len(set(flat)), "a symbol appears in two sectors"
    assert set(flat) == set(UNIVERSE)


def test_single_names_drops_index_and_unresolved():
    names = single_names()
    assert set(names).isdisjoint(NON_SINGLE_NAME)
    assert set(names).isdisjoint(UNRESOLVED)
    assert len(names) == len(UNIVERSE) - len(NON_SINGLE_NAME | UNRESOLVED)


def test_unresolved_can_be_kept_deliberately():
    assert set(UNRESOLVED) <= set(single_names(include_unresolved=True))


def test_flagged_symbols_are_in_the_universe():
    assert NON_SINGLE_NAME <= set(UNIVERSE)
    assert UNRESOLVED <= set(UNIVERSE)


def test_universe_module_has_no_project_dependencies():
    """It must stay importable on its own, with nothing to drag in."""
    import ast
    import pathlib

    import causal.universe as mod

    source = pathlib.Path(mod.__file__).read_text()
    imported = {
        node.module.split(".")[0]
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.ImportFrom) and node.module
    } | {
        alias.name.split(".")[0]
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    assert imported <= {"__future__"}, f"unexpected imports: {imported}"
