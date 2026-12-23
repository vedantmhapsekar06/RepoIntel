import pytest

from app import graph as graphs


@pytest.fixture
def built(files):
    return graphs.build(files)


def edges(g, kind):
    return {(u, v) for u, v, k in g.edges(keys=True) if k == kind}


O, P, B, M = "shop/orders.py", "shop/pricing.py", "shop/base.py", "main.py"


def test_calls_are_exactly_the_real_ones(built):
    assert edges(built[0], "calls") == {
        (f"{B}::Repository.save", f"{B}::Repository.validate"),
        (f"{O}::OrderRepository.validate", f"{B}::Repository.validate"),  # super()
        (f"{O}::OrderService.__init__", f"{O}::Mailer"),
        (f"{O}::OrderService.checkout", f"{P}::total_price"),  # aliased module import
        (f"{O}::OrderService.checkout", f"{B}::Repository.save"),  # self.repo, inherited method
        (f"{O}::OrderService.checkout", f"{O}::Mailer.send"),  # self.mailer = Mailer()
        (f"{O}::make_service", f"{O}::OrderService"),
        (f"{O}::make_service", f"{O}::OrderRepository"),
        (f"{P}::total_price", f"{P}::tax"),
        (f"{M}::run", f"{O}::make_service"),
        (f"{M}::run", f"{O}::OrderService.checkout"),  # via the return annotation
        (f"{M}::register", f"{M}::handler"),
        (M, f"{M}::run"),
        ("tests/test_pricing.py::test_tax", f"{P}::tax"),
        # main.run calls its `tax` parameter, not shop.pricing.tax: no edge.
    }


def test_inheritance_imports_and_references(built):
    g = built[0]
    assert edges(g, "inherits") == {(f"{O}::OrderRepository", f"{B}::Repository")}
    assert edges(g, "references") == {(f"{M}::register", f"{M}::run")}
    imports = edges(g, "imports")
    assert {(O, B), (O, P), (O, "ext:requests"), (M, "shop/__init__.py"), (M, O)} <= imports
    assert not any(v.startswith("ext:shop") for _, v in imports)


def test_unparseable_file_is_reported_and_still_searchable(built):
    _, chunks, failed = built
    assert failed == ["broken.py"]
    assert any(c.path == "broken.py" for c in chunks)


def test_import_cycles_and_recursion_terminate():
    g, _, _ = graphs.build({
        "a.py": "from b import x\nfrom b import *\nclass A(A): pass\ny = y\ndef f(): x(); y(); f(); missing()\n",
        "b.py": "from a import x\nfrom a import *\n",
    })
    assert edges(g, "calls") == set()


def test_src_layout_and_duplicate_definitions():
    g, _, failed = graphs.build({
        "src/pkg/__init__.py": "",
        "src/pkg/core.py": "class C:\n    @property\n    def v(self): return 1\n    @v.setter\n    def v(self, x): pass\n"
                           "try:\n    def go(): pass\nexcept Exception:\n    def go(): pass\n",
        "app.py": "from pkg.core import go\nimport pkg.core\ngo()\npkg.core.C()\n",
    })
    assert not failed
    assert {("app.py", "src/pkg/core.py::go"), ("app.py", "src/pkg/core.py::C")} <= edges(g, "calls")
    assert len([n for n in g if n.startswith("src/pkg/core.py::C.v")]) == 2


def test_long_functions_are_split_with_overlap():
    body = "\n".join(f"    x{i} = {i}" for i in range(150))
    _, chunks, _ = graphs.build({"m.py": f"def big():\n{body}\n"})
    spans = [(c.start, c.end) for c in chunks if c.node_id == "m.py::big"]
    assert spans == [(1, 35), (31, 65), (61, 95), (91, 125), (121, 151)]


def test_loop_variables_take_the_annotated_element_type():
    g, _, _ = graphs.build({"m.py": (
        "from collections.abc import Iterator\nclass A:\n    def go(self): ...\n"
        "def every() -> Iterator[A]: ...\ndef pairs() -> dict[A, int]: ...\n"
        "def one():\n    for a in every(): a.go()\n"
        "def two(): return [a.go() for a in every()]\n"
        "def three():\n    for a in pairs(): a.go()\n")})
    assert {u for u, v in edges(g, "calls") if v == "m.py::A.go"} == {"m.py::one", "m.py::two"}
