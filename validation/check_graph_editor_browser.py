import argparse
import json
import os
import time
from pathlib import Path

from selenium import webdriver
from selenium.webdriver.common.action_chains import ActionChains
from selenium.webdriver.common.by import By

parser = argparse.ArgumentParser()
parser.add_argument("--firefox", required=True)
parser.add_argument("--geckodriver", required=True)
parser.add_argument("--output", required=True)
args = parser.parse_args()
artifacts = Path(args.output).resolve()
artifacts.mkdir(parents=True, exist_ok=True)
root = Path(__file__).resolve().parents[1]
script = (root / "aiidalab_itensor_spectra/static/spin_graph.js").read_text()
graph = {
    "site_spins": [0.5] * 4,
    "exchange_edges": [
        {"i": 1, "j": 2, "J_meV": 1},
        {"i": 2, "j": 3, "J_meV": 0.7},
        {"i": 2, "j": 4, "J_meV": 0.8},
        {"i": 1, "j": 3, "J_meV": 0.2},
    ],
    "site_positions": [[140, 230], [380, 160], [620, 230], [380, 55]],
}
html = (
    """<!doctype html><html><body style="margin:25px;background:white"><h2>General spin graph — Heisenberg</h2><div id="editor"></div><script type="module">"""
    + script
    + """
const state={value:GRAPH,read_only:false,selected_site:1};const listeners={};
const model={get:k=>state[k],set:(k,v)=>{state[k]=v;(listeners['change:'+k]||[]).forEach(f=>f());},save_changes:()=>{},on:(k,f)=>(listeners[k]??=[]).push(f),off:()=>{}};
window.state=state;render({model,el:document.getElementById('editor')});window.ready=true;
</script></body></html>""".replace("GRAPH", json.dumps(graph))
)
page = artifacts / "editor-check.html"
page.write_text(html)
from selenium.webdriver.firefox.service import Service

options = webdriver.FirefoxOptions()
options.binary_location = args.firefox
options.add_argument("-headless")
os.environ["LD_LIBRARY_PATH"] = "/opt/conda/lib" + (
    ":" + os.environ["LD_LIBRARY_PATH"] if os.environ.get("LD_LIBRARY_PATH") else ""
)
os.environ["MOZ_DISABLE_CONTENT_SANDBOX"] = "1"
service = Service(executable_path=args.geckodriver, log_output=str(artifacts / "geckodriver.log"))
driver = webdriver.Firefox(options=options, service=service)
driver.set_window_size(1120, 900)
try:
    driver.get(page.as_uri())
    for _ in range(50):
        if driver.execute_script("return window.ready===true"):
            break
        time.sleep(0.1)
    assert len(driver.find_elements(By.CSS_SELECTOR, "svg circle")) == 4
    driver.find_element(By.CSS_SELECTOR, "[data-action=add]").click()
    assert len(driver.find_elements(By.CSS_SELECTOR, "svg circle")) == 5
    field = driver.find_element(By.CSS_SELECTOR, ".sg-spin")
    driver.execute_script(
        "arguments[0].value='1/2';arguments[0].dispatchEvent(new Event('change'))", field
    )
    assert driver.execute_script("return state.value.site_spins[4]") == 0.5
    driver.find_element(By.CSS_SELECTOR, "[data-action=connect]").click()
    driver.find_elements(By.CSS_SELECTOR, "svg circle")[4].click()
    driver.find_elements(By.CSS_SELECTOR, "svg circle")[0].click()
    assert driver.execute_script("return state.value.exchange_edges.length") == 5
    driver.find_elements(By.CSS_SELECTOR, "svg line[stroke=transparent]")[4].click()
    field = driver.find_element(By.CSS_SELECTOR, ".sg-j")
    driver.execute_script(
        "arguments[0].value='-0.4';arguments[0].dispatchEvent(new Event('change'))", field
    )
    assert driver.execute_script("return state.value.exchange_edges[4].J_meV") == -0.4
    driver.find_element(By.CSS_SELECTOR, "[data-action=undo]").click()
    assert driver.execute_script("return state.value.exchange_edges[4].J_meV") == 1
    circle = driver.find_elements(By.CSS_SELECTOR, "svg circle")[0]
    x = driver.execute_script("return state.value.site_positions[0][0]")
    ActionChains(driver).move_to_element(circle).click_and_hold().move_by_offset(
        45, 25
    ).release().perform()
    assert driver.execute_script("return state.value.site_positions[0][0]") > x + 20
    driver.save_screenshot(str(artifacts / "editor-preview.png"))
    print("Browser passed: render, add spin, fractional S, connect, edit J, undo, drag.")
finally:
    driver.quit()
