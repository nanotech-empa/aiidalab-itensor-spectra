from xml.etree import ElementTree

from start import get_start_widget


def test_launcher_icons_are_decorative_and_match_their_links():
    widget = get_start_widget("../model-hamiltonians", "../../..")
    try:
        root = ElementTree.fromstring(f"<root>{widget.value}</root>")
        cards = root.findall(".//a")
        assert len(cards) == 2
        for card, page, label, icon in zip(
            cards,
            ("submit", "search"),
            ("New simulation", "Search calculations"),
            ("fa-plus", "fa-search"),
        ):
            assert card.attrib["href"] == f"../model-hamiltonians/{page}.ipynb"
            assert card.findtext("span[@class='its-title']") == label
            symbol = card.find("i[@aria-hidden='true']")
            assert symbol is not None and icon in symbol.attrib["class"].split()
    finally:
        widget.close()

