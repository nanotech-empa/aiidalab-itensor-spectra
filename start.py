"""AiiDAlab launcher cards."""

import ipywidgets as ipw


def get_start_widget(appbase, jupbase):
    return ipw.HTML(
        f"""
        <style>
        .its-home{{max-width:900px;margin:0 auto;padding:18px 8px;color:#17324d;
          font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
        .its-home h1{{font-size:28px;margin:0 0 4px}}.its-home>p{{color:#657b8d;margin:0 0 20px}}
        .its-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(310px,1fr));gap:16px}}
        .its-card{{display:block;padding:20px;border:1px solid #cad9e3;border-radius:12px;
          color:inherit;text-decoration:none;background:linear-gradient(145deg,#fff,#f3f9fb);
          box-shadow:0 5px 16px #17324d14}}
        .its-card:hover{{border-color:#1485a5;box-shadow:0 8px 22px #17324d24;
          color:inherit;text-decoration:none}}
        .its-icon{{font-size:31px;color:#147d98}}.its-title{{font-weight:680;font-size:18px;
          display:block;margin:8px 0 5px}}.its-text{{font-size:13px;line-height:1.5;color:#526b7d}}
        </style>
        <div class="its-home">
          <h1>Model Hamiltonians</h1>
          <p>Spin Hamiltonians from parameters, text, sketches or imported structures.</p>
          <div class="its-grid">
            <a class="its-card" href="{appbase}/submit.ipynb" target="_blank">
              <i class="its-icon fa fa-plus" aria-hidden="true"></i><span class="its-title">New simulation</span>
              <span class="its-text">Choose a chain or general spin graph. Use ED, ground-state
              DMRG, or the restartable chain DMRG and spectra workflow.</span>
            </a>
            <a class="its-card" href="{appbase}/search.ipynb" target="_blank">
              <i class="its-icon fa fa-search" aria-hidden="true"></i><span class="its-title">Search calculations</span>
              <span class="its-text">Find spin calculations, inspect their status, and open the
              scientific viewer for completed results.</span>
            </a>
          </div>
        </div>
        """
    )
