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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--firefox", required=True)
    parser.add_argument("--geckodriver", required=True)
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
    if args.integrated:
        startup += "from aiidalab_itensor_spectra.simulation import SimulationWidget\napplication = SimulationWidget()\ndisplay(application)"
    else:
        startup += "from aiidalab_itensor_spectra.graph_editor import GraphWorkbench\nworkbench = GraphWorkbench()\ndisplay(workbench)"
    notebook = nbformat.v4.new_notebook(
        cells=[nbformat.v4.new_code_cell(startup)],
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
        driver.get(url + "/lab/tree/preview.ipynb?token=" + token)
        wait = WebDriverWait(driver, 90)
        wait.until(lambda d: d.find_elements(By.CSS_SELECTOR, ".jp-Notebook .jp-CodeCell"))
        wait.until(
            lambda d: not any(node.is_displayed() for node in d.find_elements(By.ID, "main-logo"))
        )
        driver.find_element(By.CSS_SELECTOR, ".jp-Notebook .jp-CodeCell").click()
        ActionChains(driver).key_down(Keys.CONTROL).send_keys(Keys.ENTER).key_up(
            Keys.CONTROL
        ).perform()
        print("Browser: executed preview notebook", flush=True)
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
