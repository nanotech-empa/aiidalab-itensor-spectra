"""Keep the app in the notebook's page flow instead of a scrolling output box."""

# Scope overrides to outputs containing this app. The ancestor selectors also
# cover existing notebook copies whose cell metadata still enables scrolling.
FULL_PAGE_STYLE = """
<style>
.output_scroll:has(.model-hamiltonians-page),
.model-hamiltonians-page .output_scroll,
.jp-CodeCell.jp-mod-outputsScrolled .jp-Cell-outputArea:has(.model-hamiltonians-page) {
    height: auto !important;
    max-height: none !important;
    overflow: visible !important;
    box-shadow: none !important;
    resize: none !important;
}
.jp-CodeCell.jp-mod-outputsScrolled .jp-Cell-outputArea:has(.model-hamiltonians-page)::after {
    display: none !important;
}
</style>
"""
