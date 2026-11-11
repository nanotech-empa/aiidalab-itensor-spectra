"""Exercise the live workbench in a temporary loopback-only JupyterLab server."""

import argparse
import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import nbformat
from selenium import webdriver
from selenium.webdriver.common.action_chains import ActionChains
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.support.ui import Select, WebDriverWait


def check_graph_text(driver, wait, root):
    def button(label):
        return next(
            b for b in driver.find_elements(By.TAG_NAME, "button") if b.text.strip() == label
        )

    def source():
        return driver.find_element(By.CSS_SELECTOR, ".graph-text-source textarea")

    def set_source(value):
        driver.execute_script(
            "arguments[0].value=arguments[1];arguments[0].dispatchEvent(new Event('input',{bubbles:true}));",
            source(),
            value,
        )
        wait.until(lambda d: "Draft not applied" in d.find_element(By.TAG_NAME, "body").text)

    button("Example: L50 + defect").click()
    wait.until(lambda d: "chain 50" in source().get_attribute("value"))
    button("Apply text to graph").click()
    wait.until(
        lambda d: len(d.find_elements(By.CSS_SELECTOR, ".spin-graph-editor svg circle")) == 50
    )
    wait.until(lambda d: "Try DMRG" in d.find_element(By.TAG_NAME, "body").text)
    assert not button("Solve with ED").is_enabled()
    assert driver.execute_script(
        "const s=document.querySelector('.spin-graph-editor svg');return [...s.querySelectorAll('circle')].every(c=>+c.getAttribute('cx')>=26&&+c.getAttribute('cx')<=774&&+c.getAttribute('cy')>=26&&+c.getAttribute('cy')+26<s.viewBox.baseVal.height)"
    )
    Select(driver.find_element(By.CSS_SELECTOR, ".sg-site")).select_by_value("24")
    field = driver.find_element(By.CSS_SELECTOR, ".sg-spin")
    driver.execute_script(
        "arguments[0].value='3/2';arguments[0].dispatchEvent(new Event('change'))", field
    )
    wait.until(lambda d: "site 25 S=1.5" in source().get_attribute("value"))
    set_source("chain 3 S=1/2 J=1\nsite 9 S=1")
    button("Apply text to graph").click()
    wait.until(lambda d: "Line 2:" in d.find_element(By.TAG_NAME, "body").text)
    assert len(driver.find_elements(By.CSS_SELECTOR, ".spin-graph-editor svg circle")) == 50
    button("Use current graph").click()
    wait.until(lambda d: "chain 50" in source().get_attribute("value"))
    driver.execute_script("arguments[0].scrollIntoView({block:'start'})", source())
    driver.save_screenshot(str(root / "text-chain50.png"))
    set_source("chain 2 S=1/2 J=1")
    button("Apply text to graph").click()
    wait.until(
        lambda d: len(d.find_elements(By.CSS_SELECTOR, ".spin-graph-editor svg circle")) == 2
    )
    wait.until(lambda d: button("Solve with ED").is_enabled())
    button("Solve with ED").click()
    wait.until(lambda d: "E₀ = -0.75 meV" in d.find_element(By.TAG_NAME, "body").text)
    (root / "visible-text.txt").write_text(driver.find_element(By.TAG_NAME, "body").text)
    print(
        "Browser passed: text → 50-site drawing, visible sites, ED guard, drawing → text, atomic invalid input, draft recovery and analytic dimer solve.",
        flush=True,
    )


def check_arrangement(driver, wait, root):
    def button(label):
        return driver.find_element(By.CSS_SELECTOR, f'.spin-graph-editor [data-action="{label}"]')

    def geometry():
        return driver.execute_script(
            "return [...document.querySelectorAll('.spin-graph-editor svg circle')].map(c=>[+c.getAttribute('cx'),+c.getAttribute('cy')])"
        )

    def clear_nodes():
        positions = geometry()
        return all(
            abs(a[0] - b[0]) >= 88 or abs(a[1] - b[1]) >= 98
            for i, a in enumerate(positions)
            for b in positions[:i]
        )

    source = driver.find_element(By.CSS_SELECTOR, ".graph-text-source textarea")
    text = "sites 6 S=0.5\nsite 5 S=1\nsite 6 S=1\nbond 1 2 J=1\nbond 1 3 J=0.2\nbond 2 3 J=0.7\nbond 2 4 J=0.8\nbond 4 5 J=0.5\nbond 5 6 J=0.2"
    driver.execute_script(
        "arguments[0].value=arguments[1];arguments[0].dispatchEvent(new Event('input',{bubbles:true}));",
        source,
        text,
    )
    wait.until(lambda d: "Draft not applied" in d.find_element(By.TAG_NAME, "body").text)
    next(
        b
        for b in driver.find_elements(By.TAG_NAME, "button")
        if b.text.strip() == "Apply text to graph"
    ).click()
    wait.until(lambda d: len(geometry()) == 6 and clear_nodes())
    # Check actual rendered label rectangles, including site labels below circles.
    assert driver.execute_script("""const svg=document.querySelector('.spin-graph-editor svg');
      const boxes=[...svg.querySelectorAll('circle,.sg-site-label')].map(n=>n.getBBox());
      const labels=[...svg.querySelectorAll('.sg-edge-label')].map(n=>n.getBBox());
      const overlap=(a,b)=>a.x<b.x+b.width&&a.x+a.width>b.x&&a.y<b.y+b.height&&a.y+a.height>b.y;
      return labels.every((a,i)=>!boxes.some(b=>overlap(a,b))&&!labels.slice(0,i).some(b=>overlap(a,b)));""")
    circles = driver.find_elements(By.CSS_SELECTOR, ".spin-graph-editor svg circle")
    driver.execute_script("arguments[0].scrollIntoView({block:'center'})", circles[0])
    rectangles = [c.rect for c in circles[:2]]
    ActionChains(driver).move_to_element(circles[0]).click_and_hold().move_by_offset(
        round(rectangles[1]["x"] - rectangles[0]["x"]),
        round(rectangles[1]["y"] - rectangles[0]["y"]),
    ).release().perform()
    wait.until(lambda d: not clear_nodes())
    overlapping = geometry()
    button("arrange").click()
    wait.until(lambda d: clear_nodes())
    assert source.get_attribute("value") == text
    button("undo").click()
    wait.until(lambda d: geometry() == overlapping)
    button("arrange").click()
    wait.until(lambda d: clear_nodes())
    before = geometry()
    driver.execute_script("arguments[0].scrollIntoView({block:'start'})", button("arrange"))
    driver.save_screenshot(str(root / "arranged-six-spins.png"))
    button("connect").click()
    driver.find_elements(By.CSS_SELECTOR, ".spin-graph-editor svg circle")[0].click()
    driver.find_elements(By.CSS_SELECTOR, ".spin-graph-editor svg circle")[5].click()
    wait.until(
        lambda d: (
            len(d.find_elements(By.CSS_SELECTOR, ".sg-edge option")) == 8 and geometry() != before
        )
    )
    button("undo").click()
    wait.until(
        lambda d: (
            len(d.find_elements(By.CSS_SELECTOR, ".sg-edge option")) == 7 and geometry() == before
        )
    )
    (root / "visible-text.txt").write_text(driver.find_element(By.TAG_NAME, "body").text)
    print(
        "Browser passed: six-site text graph automatically arranged, rendered labels separated, drag/Arrange/Undo, automatic arrangement after adding a bond and combined Undo.",
        flush=True,
    )


def check_no_output_scroll(driver, wait, root, classic):
    def assert_expanded():
        measurements = driver.execute_script("""
            const app = document.querySelector('.model-hamiltonians-page');
            const areas = [];
            for (let node = app; node; node = node.parentElement) {
                if (node.matches('.output_scroll, .jp-Cell-outputArea')) {
                    const css = getComputedStyle(node);
                    areas.push({height: node.clientHeight, content: node.scrollHeight,
                        overflow: css.overflowY, shadow: css.boxShadow});
                }
            }
            return areas;
        """)
        assert measurements, "No notebook output container found"
        assert all(
            item["overflow"] == "visible"
            and item["height"] >= item["content"] - 2
            and item["shadow"] == "none"
            for item in measurements
        ), measurements

    # Reproduce the fixed-height output shown in the report, even in an old copy
    # with scrolling enabled or a manually resized JupyterLab output.
    if classic:
        driver.execute_script("""
            const cell = Jupyter.notebook.get_cells().find(c => c.cell_type === 'code');
            cell.output_area.scroll_state = true;
            cell.output_area.scroll_area();
        """)
    else:
        driver.execute_script("""
            document.querySelector('.jp-CodeCell').classList.add('jp-mod-outputsScrolled');
            document.querySelector('.jp-Cell-outputArea').style.height = '300px';
        """)
    assert_expanded()
    Select(
        driver.find_element(By.CSS_SELECTOR, ".model-hamiltonians-selector select")
    ).select_by_visible_text("General spin graph / custom Hamiltonian")
    wait.until(
        lambda d: len(d.find_elements(By.CSS_SELECTOR, ".spin-graph-editor svg circle")) == 4
    )
    assert_expanded()
    next(
        b for b in driver.find_elements(By.TAG_NAME, "button") if b.text.strip() == "Solve with ED"
    ).click()
    wait.until(lambda d: "E₀ =" in d.find_element(By.TAG_NAME, "body").text)
    wait.until(lambda d: d.find_elements(By.CSS_SELECTOR, ".model-hamiltonians-page img"))
    assert_expanded()
    # Unrelated notebook outputs retain their scroll behavior.
    assert driver.execute_script("""
        const control = document.createElement('div');
        control.className = 'output_scroll';
        control.style.cssText = 'height:100px;overflow:auto';
        document.body.append(control);
        const unchanged = getComputedStyle(control).overflowY === 'auto' && control.clientHeight === 100;
        control.remove(); return unchanged;
    """)
    driver.execute_script(
        "document.querySelector('.model-hamiltonians-page').scrollIntoView({block:'start'})"
    )
    driver.save_screenshot(str(root / "expanded-app.png"))
    print(
        "Browser passed: app expands in chain and graph views, including ED plots, with output scrolling enabled; unrelated output unaffected.",
        flush=True,
    )


def check_hubbard(driver, wait, root):
    def button(label):
        return next(
            b
            for b in driver.find_elements(By.CSS_SELECTOR, ".hubbard-workbench button")
            if b.text.strip() == label
        )

    def status():
        return driver.find_element(By.CSS_SELECTOR, ".hubbard-status").text

    def set_text(value):
        field = driver.find_element(By.CSS_SELECTOR, ".hubbard-text-source textarea")
        driver.execute_script(
            "arguments[0].value=arguments[1];arguments[0].dispatchEvent(new Event('input',{bubbles:true}));",
            field,
            value,
        )
        wait.until(
            lambda d: (
                "Draft not applied" in d.find_element(By.CSS_SELECTOR, ".hubbard-workbench").text
            )
        )

    def set_number(label, value):
        item = next(
            e
            for e in driver.find_elements(By.CSS_SELECTOR, ".hubbard-workbench .widget-label")
            if e.text.strip() == label
        )
        field = item.find_element(By.XPATH, "..").find_element(By.TAG_NAME, "input")
        driver.execute_script(
            "arguments[0].value=arguments[1];arguments[0].dispatchEvent(new Event('input',{bubbles:true}));arguments[0].dispatchEvent(new Event('change',{bubbles:true}));",
            field,
            str(value),
        )

    selector = driver.find_element(By.CSS_SELECTOR, ".model-hamiltonians-selector select")
    driver.execute_script(
        "document.querySelector('.jp-CodeCell').classList.add('jp-mod-outputsScrolled')"
    )
    Select(selector).select_by_visible_text("Hubbard / extended Hubbard")
    wait.until(lambda d: len(d.find_elements(By.CSS_SELECTOR, ".hubbard-graph-editor circle")) == 2)
    button("Solve with ED").click()
    wait.until(
        lambda d: (
            "1000 meV" in status() and d.find_elements(By.CSS_SELECTOR, ".hubbard-workbench img")
        )
    )
    assert "Spin checks identify a singlet" in status()
    driver.find_element(By.CSS_SELECTOR, ".hubbard-graph-editor [data-action=add]").click()
    wait.until(lambda d: len(d.find_elements(By.CSS_SELECTOR, ".hubbard-graph-editor circle")) == 3)
    field = driver.find_element(By.CSS_SELECTOR, ".hb-u")
    driver.execute_script(
        "arguments[0].value='5';arguments[0].dispatchEvent(new Event('change'))", field
    )
    wait.until(
        lambda d: (
            "site 3 U=5"
            in d.find_element(By.CSS_SELECTOR, ".hubbard-text-source textarea").get_attribute(
                "value"
            )
        )
    )
    driver.find_element(By.CSS_SELECTOR, ".hubbard-graph-editor [data-action=connect]").click()
    driver.find_elements(By.CSS_SELECTOR, ".hubbard-graph-editor circle")[0].click()
    driver.find_elements(By.CSS_SELECTOR, ".hubbard-graph-editor circle")[2].click()
    wait.until(
        lambda d: (
            "bond 1 3 t=1"
            in d.find_element(By.CSS_SELECTOR, ".hubbard-text-source textarea").get_attribute(
                "value"
            )
        )
    )
    driver.find_element(By.CSS_SELECTOR, ".hubbard-graph-editor [data-action=undo]").click()
    wait.until(
        lambda d: (
            "bond 1 3"
            not in d.find_element(By.CSS_SELECTOR, ".hubbard-text-source textarea").get_attribute(
                "value"
            )
        )
    )
    print(
        "Browser: Hubbard analytic dimer, drawing edits, text sync, automatic arrangement and Undo passed",
        flush=True,
    )
    preset = next(
        s
        for s in driver.find_elements(By.CSS_SELECTOR, ".hubbard-workbench select")
        if "Phenalenyl dimer" in s.text
    )
    Select(preset).select_by_visible_text("Phenalenyl dimer · 0°")
    button("Load example").click()
    wait.until(
        lambda d: len(d.find_elements(By.CSS_SELECTOR, ".hubbard-graph-editor circle")) == 26
    )
    wait.until(lambda d: not button("Solve with ED").is_enabled())
    assert "Try DMRG" in driver.find_element(By.CSS_SELECTOR, ".hubbard-workbench").text
    solver = next(
        s
        for s in driver.find_elements(By.CSS_SELECTOR, ".hubbard-workbench select")
        if "Exact diagonalization" in s.text
    )
    Select(solver).select_by_visible_text("DMRG — ground state")
    button("Suggest better order").click()
    wait.until(
        lambda d: "Proposed order:" in d.find_element(By.CSS_SELECTOR, ".hubbard-workbench").text
    )
    button("Apply proposed order").click()
    button("Use paper order").click()
    button("Export complete model").click()
    exported = next(
        a
        for a in driver.find_elements(By.CSS_SELECTOR, ".hubbard-workbench a")
        if a.get_attribute("download") == "hubbard-model.json"
    )
    import base64

    payload = json.loads(base64.b64decode(exported.get_attribute("href").split(",")[1]))
    assert payload["order"] == list(range(1, 27))
    assert len(payload["model"]["hoppings"]) == 35 and len(payload["model"]["interactions"]) == 31
    print(
        "Browser: phenalenyl reference, ED guard, suggest/apply/paper order and complete export passed",
        flush=True,
    )
    set_text("chain 4 t=1 U=4 V=1\nbond 1 3 t=.2 V=.3")
    button("Apply text to graph").click()
    wait.until(lambda d: len(d.find_elements(By.CSS_SELECTOR, ".hubbard-graph-editor circle")) == 4)
    set_number("Max sweeps", 6)
    set_number("Bond cap", 32)
    button("Run Hubbard DMRG").click()
    wait.until(lambda d: button("Stop DMRG").is_enabled())
    button("Stop DMRG").click()
    wait.until(lambda d: "Hubbard DMRG stopped" in status())
    wait.until(lambda d: button("Run Hubbard DMRG").is_enabled())
    button("Run Hubbard DMRG").click()
    wait.until(lambda d: "E₀ =" in status() and "DMRG" in status())
    wait.until(
        lambda d: any(
            a.get_attribute("download") == "hubbard-results.json"
            for a in d.find_elements(By.CSS_SELECTOR, ".hubbard-workbench a")
        )
    )
    assert "Spin checks identify a singlet" in status()
    assert "provisional" not in status()
    driver.execute_script(
        "document.querySelector('.hubbard-status').scrollIntoView({block:'start'})"
    )
    driver.save_screenshot(str(root / "hubbard-results.png"))
    assert driver.execute_script(
        "const app=document.querySelector('.hubbard-workbench');let n=app;while(n){if(n.matches('.jp-Cell-outputArea,.output_scroll')){const css=getComputedStyle(n);if(css.overflowY!=='visible'||n.clientHeight<n.scrollHeight-2)return false;}n=n.parentElement;}return true"
    )
    (root / "visible-text.txt").write_text(driver.find_element(By.TAG_NAME, "body").text)
    print(
        "Browser passed: unified Hubbard GUI; real fermionic ED/DMRG, singlet/triplet gap, stop/restart, published preset and ordering controls, complete model/results export, full page height.",
        flush=True,
    )


def check_page_layout(driver, wait, root, page, classic):
    """Check canonical app entry points as their output changes, without submitting."""
    selector = ".itensor-spectra-page, .model-hamiltonians-page"
    wait.until(lambda d: d.find_elements(By.CSS_SELECTOR, selector))
    if page == "view":
        wait.until(lambda d: d.find_elements(By.CSS_SELECTOR, ".itensor-spectra-page img"))

    if classic:
        driver.execute_script("""
            const cell = Jupyter.notebook.get_cells().find(c => c.cell_type === 'code');
            cell.output_area.scroll_state = true;
            cell.output_area.scroll_area();
        """)
    else:
        driver.execute_script("""
            document.querySelector('.jp-CodeCell').classList.add('jp-mod-outputsScrolled');
            document.querySelector('.jp-Cell-outputArea').style.height = '300px';
        """)

    checks = []

    def expanded(label):
        measurements = driver.execute_script("""
            const app = document.querySelector(arguments[0]);
            const nodes = [...app.querySelectorAll('.output_scroll')];
            for (let n = app; n; n = n.parentElement) {
                if (n.matches('.output_scroll, .jp-Cell-outputArea')) nodes.push(n);
            }
            return [...new Set(nodes)].map(n => {
                const css = getComputedStyle(n);
                return {height:n.clientHeight, content:n.scrollHeight,
                    overflow:css.overflowY, shadow:css.boxShadow};
            });
        """, selector)
        assert measurements, "No notebook output container found"
        assert all(
            m["overflow"] == "visible" and m["height"] >= m["content"] - 2
            and m["shadow"] == "none" for m in measurements
        ), measurements
        checks.append({"view": label, "outputs": measurements})

    expanded("initial")
    if page == "view":
        def button(label):
            element = next(b for b in driver.find_elements(By.TAG_NAME, "button")
                           if b.text.strip() == label)
            driver.execute_script("arguments[0].scrollIntoView({block:'center'})", element)
            return element

        previous = driver.find_element(By.CSS_SELECTOR, ".itensor-spectra-page img").get_attribute("src")
        button("Selected sites").click()
        wait.until(lambda d: d.find_element(By.CSS_SELECTOR, ".itensor-spectra-page img").get_attribute("src") != previous)
        sites = next(s for s in driver.find_elements(By.TAG_NAME, "select")
                     if s.get_attribute("multiple"))
        Select(sites).select_by_index(len(Select(sites).options) - 1)
        expanded("selected sites")
        button("Task diagnostics").click()
        wait.until(lambda d: "Max discarded weight" in d.find_element(By.TAG_NAME, "body").text)
        driver.execute_script("document.querySelectorAll('.itensor-spectra-page details').forEach(d=>d.open=true)")
        expanded("diagnostics and expanded input tables")
        assert driver.execute_script("""
            return [...document.querySelectorAll('.itensor-spectra-page div, .itensor-spectra-page pre')]
                .filter(n => n.clientHeight && n.scrollHeight > n.clientHeight + 2)
                .every(n => !['auto','scroll'].includes(getComputedStyle(n).overflowY));
        """), "A results table still has an inner scrollbar"
        button("Heatmap").click()
        expanded("heatmap after diagnostics")
    driver.execute_script("document.querySelector(arguments[0]).scrollIntoView({block:'start'})",
                          selector)
    driver.save_screenshot(str(root / "expanded-page.png"))
    (root / "layout-checks.json").write_text(json.dumps(checks, indent=2))
    print(f"Browser passed: canonical {page}.ipynb expands with notebook scrolling enabled.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--firefox", required=True)
    parser.add_argument("--geckodriver", required=True)
    parser.add_argument(
        "--hubbard",
        action="store_true",
        help="Check the integrated Hubbard module and actual local DMRG",
    )
    parser.add_argument(
        "--classic", action="store_true", help="Check the classic notebook interface"
    )
    parser.add_argument(
        "--no-output-scroll",
        action="store_true",
        help="Check page-height output before and after ED instead of running DMRG",
    )
    parser.add_argument(
        "--arrangement",
        action="store_true",
        help="Check drawing arrangement and automatic layout instead of running DMRG",
    )
    parser.add_argument(
        "--integrated",
        action="store_true",
        help="Use the normal unified app and the installed AiiDA backend",
    )
    parser.add_argument(
        "--graph-text",
        action="store_true",
        help="Check text/drawing synchronization and ED instead of running DMRG",
    )
    parser.add_argument("--page", choices=["submit", "search", "restart", "view"],
                        help="Validate a tracked app notebook without submitting calculations")
    parser.add_argument("--results-uuid", help="Completed result UUID for --page view")
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    app = Path(__file__).resolve().parents[1]
    backend = app.parent / "itensor-spin-graph" / "src"
    startup = (
        "import sys\n"
        + f"sys.path[:0] = {json.dumps([str(app)] if args.integrated else [str(backend), str(app)])}\n"
        + "from IPython.display import display\n"
    )
    if args.no_output_scroll or args.page:
        startup += 'get_ipython().run_line_magic("matplotlib", "inline")\n'
    if args.page:
        tracked = nbformat.read(app / f"{args.page}.ipynb", as_version=4)
        startup += f"jupyter_notebook_url = {('?uuid=' + (args.results_uuid or ''))!r}\n"
        startup += "\n".join(c.source for c in tracked.cells if c.cell_type == "code")
    elif args.integrated:
        startup += "from aiidalab_itensor_spectra.simulation import SimulationWidget\napplication = SimulationWidget()\ndisplay(application)"
    else:
        startup += "from aiidalab_itensor_spectra.graph_editor import GraphWorkbench\nworkbench = GraphWorkbench()\ndisplay(workbench)"
    notebook = nbformat.v4.new_notebook(
        cells=[
            nbformat.v4.new_code_cell(startup, metadata={"scrolled": bool(args.no_output_scroll)})
        ],
        metadata={
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}
        },
    )
    nbformat.write(notebook, root / "preview.ipynb")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    token = secrets.token_hex(24)
    config = root / "jupyter_config.py"
    config.write_text(
        f"c.IdentityProvider.token = {token!r}\nc.ServerApp.root_dir = {str(root)!r}\nc.LabApp.expose_app_in_browser = True\nc.ServerApp.shutdown_no_activity_timeout = 300\n"
    )
    config.chmod(0o600)
    env = {
        **os.environ,
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MPLBACKEND": "Agg",
        "MOZ_DISABLE_CONTENT_SANDBOX": "1",
        "LD_LIBRARY_PATH": "/opt/conda/lib"
        + (":" + os.environ["LD_LIBRARY_PATH"] if os.environ.get("LD_LIBRARY_PATH") else ""),
    }
    server_log = (root / "jupyter.log").open("w")
    server = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "jupyterlab",
            "--config",
            str(config),
            "--ip=127.0.0.1",
            f"--port={port}",
            "--no-browser",
        ],
        env=env,
        stdout=server_log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    driver = None
    try:
        url = f"http://127.0.0.1:{port}"
        for _ in range(180):
            try:
                request = urllib.request.Request(
                    url + "/api/status", headers={"Authorization": "token " + token}
                )
                with urllib.request.urlopen(request, timeout=1) as response:
                    if response.status == 200:
                        break
            except OSError:
                time.sleep(0.25)
        options = webdriver.FirefoxOptions()
        options.binary_location = args.firefox
        options.add_argument("-headless")
        options.page_load_strategy = "eager"
        # Firefox needs these variables when launched by geckodriver.
        os.environ.update(
            {key: env[key] for key in ("MOZ_DISABLE_CONTENT_SANDBOX", "LD_LIBRARY_PATH")}
        )
        driver = webdriver.Firefox(
            options=options,
            service=Service(args.geckodriver, log_output=str(root / "geckodriver.log")),
        )
        driver.set_window_size(1360, 1000)
        driver.set_page_load_timeout(45)
        notebook_path = (
            "/nbclassic/notebooks/preview.ipynb" if args.classic else "/lab/tree/preview.ipynb"
        )
        driver.get(url + notebook_path + "?token=" + token)
        wait = WebDriverWait(driver, 300 if args.hubbard else 90)
        if args.classic:
            wait.until(
                lambda d: d.execute_script(
                    "return !!(window.Jupyter && Jupyter.notebook && Jupyter.notebook.kernel && Jupyter.notebook.kernel.is_connected())"
                )
            )
            loaded = driver.execute_async_script("""
                const done = arguments[arguments.length - 1];
                require(['nbextensions/jupyter-js-widgets/extension'], extension => {
                    Promise.resolve(extension.load_ipython_extension()).then(
                        () => done(true), error => done(String(error)));
                }, error => done(String(error)));
            """)
            assert loaded is True, loaded
            driver.execute_script("Jupyter.notebook.execute_all_cells()")
        else:
            wait.until(lambda d: d.find_elements(By.CSS_SELECTOR, ".jp-Notebook .jp-CodeCell"))
            wait.until(
                lambda d: (
                    not any(node.is_displayed() for node in d.find_elements(By.ID, "main-logo"))
                )
            )
            driver.find_element(By.CSS_SELECTOR, ".jp-Notebook .jp-CodeCell").click()
            ActionChains(driver).key_down(Keys.CONTROL).send_keys(Keys.ENTER).key_up(
                Keys.CONTROL
            ).perform()
        print("Browser: executed preview notebook", flush=True)
        if args.page:
            check_page_layout(driver, wait, root, args.page, args.classic)
            return
        if args.hubbard:
            wait.until(
                lambda d: d.find_elements(By.CSS_SELECTOR, ".model-hamiltonians-selector select")
            )
            check_hubbard(driver, wait, root)
            return
        if args.no_output_scroll:
            wait.until(
                lambda d: d.find_elements(By.CSS_SELECTOR, ".model-hamiltonians-selector select")
            )
            check_no_output_scroll(driver, wait, root, args.classic)
            return
        if args.integrated:
            selector = wait.until(
                lambda d: d.find_element(By.CSS_SELECTOR, ".model-hamiltonians-selector select")
            )

            def find_button(label):
                return next(
                    b
                    for b in driver.find_elements(By.TAG_NAME, "button")
                    if b.text.strip() == label
                )

            find_button("Edit this chain as text / drawing").click()
            wait.until(
                lambda d: (
                    len(d.find_elements(By.CSS_SELECTOR, ".spin-graph-editor svg circle")) == 11
                )
            )
            textarea = driver.find_element(By.CSS_SELECTOR, ".graph-text-source textarea")
            assert "chain 11" in textarea.get_attribute("value")
            driver.execute_script(
                "arguments[0].value='chain 3 S=1/2 J=2\\nsite 2 S=1';arguments[0].dispatchEvent(new Event('input',{bubbles:true}));",
                textarea,
            )
            wait.until(lambda d: "Draft not applied" in d.find_element(By.TAG_NAME, "body").text)
            find_button("Apply text to graph").click()
            wait.until(
                lambda d: (
                    len(d.find_elements(By.CSS_SELECTOR, ".spin-graph-editor svg circle")) == 3
                )
            )
            find_button("Use this chain for DMRG + spectra").click()
            wait.until(
                lambda d: (
                    Select(selector).first_selected_option.text
                    == "General nearest-neighbour mixed-spin chain"
                )
            )
            wait.until(
                lambda d: any(
                    field.get_attribute("value") == "0.5, 1.0, 0.5"
                    for field in d.find_elements(By.TAG_NAME, "input")
                )
            )
            wait.until(
                lambda d: (
                    "No calculation has been submitted" in d.find_element(By.TAG_NAME, "body").text
                )
            )
            find_button("Edit this chain as text / drawing").click()
            textarea = wait.until(
                lambda d: d.find_element(By.CSS_SELECTOR, ".graph-text-source textarea")
            )
            driver.execute_script(
                "arguments[0].value='chain 4 S=1/2 J=1';arguments[0].dispatchEvent(new Event('input',{bubbles:true}));",
                textarea,
            )
            wait.until(lambda d: "Draft not applied" in d.find_element(By.TAG_NAME, "body").text)
            find_button("Apply text to graph").click()
            print(
                "Browser: unified app, chain ↔ text/graph physics transfer, no submission",
                flush=True,
            )
        wait.until(
            lambda d: len(d.find_elements(By.CSS_SELECTOR, ".spin-graph-editor svg circle")) == 4
        )
        if args.arrangement:
            check_arrangement(driver, wait, root)
            return
        if args.graph_text:
            check_graph_text(driver, wait, root)
            return
        for _ in range(5):
            driver.find_element(By.CSS_SELECTOR, ".spin-graph-editor [data-action=add]").click()
        wait.until(lambda d: "Try DMRG" in d.find_element(By.TAG_NAME, "body").text)
        solve_ed = next(
            button
            for button in driver.find_elements(By.TAG_NAME, "button")
            if button.text.strip() == "Solve with ED"
        )
        assert not solve_ed.is_enabled()
        print("Browser: ED size guard passed", flush=True)
        dropdown = next(
            select
            for select in driver.find_elements(By.TAG_NAME, "select")
            if "DMRG — ground state" in select.text
        )
        Select(dropdown).select_by_visible_text("DMRG — ground state")

        def button(text):
            return next(
                b for b in driver.find_elements(By.TAG_NAME, "button") if b.text.strip() == text
            )

        wait.until(lambda d: button("Suggest better order").is_displayed())
        button("Suggest better order").click()
        wait.until(lambda d: "Proposed order:" in d.find_element(By.TAG_NAME, "body").text)
        button("Apply proposed order").click()
        print("Browser: ordering review and apply passed", flush=True)
        button("Run DMRG").click()
        wait.until(lambda d: button("Stop DMRG").is_enabled())
        button("Stop DMRG").click()
        wait.until(lambda d: "process was stopped" in d.find_element(By.TAG_NAME, "body").text)
        print("Browser: DMRG start/stop passed", flush=True)
        button("Run DMRG").click()
        wait.until(lambda d: "DMRG energy =" in d.find_element(By.TAG_NAME, "body").text)
        wait.until(
            lambda d: "Download full convergence report" in d.find_element(By.TAG_NAME, "body").text
        )
        driver.execute_script("arguments[0].scrollIntoView({block:'start'})", dropdown)
        driver.save_screenshot(str(root / "dmrg-workbench.png"))
        (root / "visible-text.txt").write_text(driver.find_element(By.TAG_NAME, "body").text)
        print(
            "Browser passed: live widgets, ED size guard, DMRG selector, ordering suggestion/apply, start/stop/restart, real Julia result and report."
        )
    except BaseException:
        if driver is not None:
            driver.save_screenshot(str(root / "failure.png"))
            (root / "failure-text.txt").write_text(driver.find_element(By.TAG_NAME, "body").text)
        raise
    finally:
        if driver is not None:
            driver.quit()
        os.killpg(server.pid, signal.SIGTERM)
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(server.pid, signal.SIGKILL)
            server.wait(timeout=5)
        server_log.close()
        config.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
