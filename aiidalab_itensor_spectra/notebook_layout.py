"""Keep the app in the notebook's page flow instead of a scrolling output box."""

# Scope front-end sizing overrides to every app entry point. Cell metadata
# alone cannot prevent automatic scrolling when plots or tables grow.
FULL_PAGE_STYLE = """
<style>
.output_scroll:has(:is(.model-hamiltonians-page, .itensor-spectra-page)),
:is(.model-hamiltonians-page, .itensor-spectra-page) .output_scroll,
.jp-CodeCell.jp-mod-outputsScrolled .jp-Cell-outputArea:has(:is(.model-hamiltonians-page, .itensor-spectra-page)) {
    height: auto !important;
    max-height: none !important;
    overflow: visible !important;
    box-shadow: none !important;
    resize: none !important;
}
.jp-CodeCell.jp-mod-outputsScrolled .jp-Cell-outputArea:has(:is(.model-hamiltonians-page, .itensor-spectra-page))::after {
    display: none !important;
}
</style>
"""
