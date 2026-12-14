"""Replay Figure 7 from aggregate source tables; no private checkout or HCP files needed.

Default: selected original20/20 peak-rFCD figure, full supported fALFF range,
no in-panel range note. Optional additional40 version uses its own frozen bins.
This renders existing results; it does not fit or score participant predictions.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/figure_7'
STYLE = dict(color_by='margin_tau120', cmap='turbo', draw_order='value',
    xlim=(-.6, 1.), xticks=(-.4, 0., .4, .8), ylim=None,
    line_width=.6, line_alpha=.85, xlabel='Within-ROI correlation', ylabel='Density',
    colorbar_panels=(), auditory_rois=(23,173,172,102,123,106,174,124,127,128,129,175,149),
    ridge_scale='equal', ridge_height=.8, ridge_color='#4C8DBF',
    ridge_fill_alpha=.5, ridge_line_width=.7, f_xlim=(-.6,1.), f_xticks=(-.4,0.,.4,.8))

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def records(path):
    with Path(path).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))

def rational_from_falff(falff, calibration, kappa):
    """Unscaled simulation response; NaN outside numerical support.

    The held-out predictor additionally uses training regional baselines and a
    shared fitted scale. The response at a bin's mean fALFF is not its mean
    prediction; the figure therefore reads the original prediction aggregates.
    """
    f = np.asarray(falff, dtype=float)
    c = np.asarray(calibration, dtype=float)
    margin = np.exp(np.interp(f, c[:, 1], np.log(c[:, 0]), left=np.nan, right=np.nan))
    return 1 / (1 + kappa * margin)

def load_data(data_dir=DATA):
    folder = Path(data_dir)
    p = json.loads((folder / 'provenance.json').read_text(encoding='utf-8'))
    expected = {'regional_means.csv', 'auditory_means.csv', 'regional_kde_curves.csv',
        'regional_color_scale.csv', 'simulation_calibration.csv', 'original20_bins.csv',
        'additional40_bins.csv'}
    if set(p['source_files']) != expected:
        raise ValueError('Unexpected source-file manifest')
    for name, digest in p['source_files'].items():
        if sha256(folder / name) != digest:
            raise ValueError(f'Source checksum differs: {name}')
    group = records(folder / 'regional_means.csv')
    if [int(r['ROI_zero_based']) for r in group] != list(range(360)):
        raise ValueError('Expected 360 unique regional means in parcel order')
    x = np.array([float(r['mean_fALFF_40']) for r in group])
    v = np.array([float(r['mean_rFCD_peak_40']) for r in group])
    colors = records(folder / 'regional_color_scale.csv')
    if [int(r['ROI_zero_based']) for r in colors] != list(range(180)):
        raise ValueError('Expected 180 left-hemisphere color-scale rows')
    old_f = np.array([float(r['mean_fALFF_40']) for r in colors])
    margin = np.array([float(r['Gprime_tau120']) for r in colors])
    names = [r['ROI'] for r in colors]
    kde = records(folder / 'regional_kde_curves.csv')
    if [(int(r['ROI_zero_based']), int(r['point'])) for r in kde] != [(i,j) for i in range(180) for j in range(50)]:
        raise ValueError('Expected 180 ordered 50-point KDEs')
    curves = [(np.array([float(r['correlation']) for r in kde[i*50:(i+1)*50]]),
               np.array([float(r['density']) for r in kde[i*50:(i+1)*50]])) for i in range(180)]
    auditory = records(folder / 'auditory_means.csv')
    rois = np.array(STYLE['auditory_rois'])
    if [int(r['ROI_zero_based']) for r in auditory] != rois.tolist() or [r['ROI'] for r in auditory] != [names[r] for r in rois]:
        raise ValueError('Auditory rows do not match the ridge order')
    mean = np.array([float(r['mean_fALFF_40']) for r in auditory])
    sem = np.array([float(r['participant_SEM_fALFF']) for r in auditory])
    np.testing.assert_allclose(mean, x[rois], atol=1e-6, rtol=0)
    np.testing.assert_allclose(old_f, x[:180], atol=1e-6, rtol=0)
    calibration = np.array([[float(r[k]) for k in ('Gprime','mean_fALFF','mean_rFCD_peak')]
                            for r in records(folder / 'simulation_calibration.csv')])
    if calibration.shape != (8, 3) or not np.all(np.diff(calibration[:,1]) > 0):
        raise ValueError('Expected eight ordered calibration gains')
    model = p['model']
    np.testing.assert_array_equal(calibration[[0,-1],1], model['fALFF_support'])
    fit = 1 / (1 + model['kappa'] * calibration[:,0])
    r2 = 1 - np.sum((fit-calibration[:,2])**2) / np.sum((calibration[:,2]-calibration[:,2].mean())**2)
    np.testing.assert_allclose(r2, model['simulation_fit_R2'], rtol=0, atol=1e-14)
    bins = {}
    for cohort in ('original20', 'additional40'):
        rows = records(folder / f'{cohort}_bins.csv')
        b = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
        if (len(rows) != 11 or not np.array_equal(b['bin'], np.arange(11))
                or not np.all(np.diff(b['mean_fALFF']) > 0)
                or not np.all(b['cells'] == b['cells'].astype(int))
                or b['cells'].sum() != p['cohorts'][cohort]['coverage']['supported_cells']
                or not np.all(b['observed_sem'] >= 0)):
            raise ValueError('Invalid held-out bin structure or coverage')
        bins[cohort] = b
    arrays = [x, v, old_f, margin, mean, sem, calibration, *[q for c in curves for q in c],
              *[v for b in bins.values() for v in b.values()]]
    if not all(np.isfinite(q).all() for q in arrays) or not np.all(margin > 0):
        raise ValueError('Nonfinite aggregate or nonpositive margin')
    return dict(x=x, v=v, bins=bins, calibration=calibration, provenance=p,
                a_inputs=(mean, sem, rois, names, curves, old_f, margin, []))

def configure_plotting():
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Arial','Helvetica','DejaVu Sans'],
        'font.size': 8, 'axes.labelsize': 8, 'axes.linewidth': .65,
        'axes.spines.top': False, 'axes.spines.right': False,
        'xtick.labelsize': 7, 'ytick.labelsize': 7, 'xtick.major.size': 3, 'ytick.major.size': 3,
        'svg.fonttype': 'none', 'pdf.fonttype': 42,
    })

def color_scale(falff, margin):
    """Per-ROI colours, the scalar mappable for a colourbar, and whether to invert the colourbar."""
    import matplotlib
    from matplotlib.colors import LogNorm, Normalize
    s = STYLE
    kind = s["color_by"]
    if kind == "margin_tau120":                   # small G' is near-critical: reversed map, inverted colourbar
        values, norm, cmap, invert = margin, LogNorm(margin.min(), margin.max()), s["cmap"] + "_r", True
    elif kind == "legacy_G":
        values = 1 - (0.2 / falff) ** (1 / 0.24)
        norm, cmap, invert = Normalize(values.min(), values.max()), s["cmap"], False
    elif kind == "falff":
        values, norm, cmap, invert = falff, Normalize(falff.min(), falff.max()), s["cmap"], False
    else:
        raise ValueError(f"STYLE['color_by'] must be margin_tau120, legacy_G or falff, not {kind!r}")
    cm = matplotlib.colormaps[cmap]
    sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=cm)
    return values, [cm(norm(v)) for v in values], sm, invert

def order(values):
    if STYLE["draw_order"] == "roi":
        return list(range(len(values)))
    nearness = -values if STYLE["color_by"] == "margin_tau120" else values
    return list(np.argsort(nearness))

def style_axes(ax, xlim, xticks):
    from matplotlib.ticker import FixedLocator
    ax.set_xlim(*xlim)
    ax.xaxis.set_major_locator(FixedLocator(xticks))
    ax.spines[["top", "right"]].set_visible(False)

def draw_A(fig, ax, curves, falff, margin, names, overlays):
    s = STYLE
    values, colors, sm, invert = color_scale(falff, margin)
    for r in order(values):
        x, y = curves[r]
        ax.plot(x, y, color=colors[r], lw=s["line_width"], alpha=s["line_alpha"])
    style_axes(ax, s["xlim"], s["xticks"])
    if s["ylim"]:
        ax.set_ylim(*s["ylim"])
    else:
        ax.set_ylim(bottom=0)
    ax.set(xlabel=s["xlabel"], ylabel=s["ylabel"])
    if "A" in s["colorbar_panels"]:
        add_colorbar(fig, ax, sm, invert)

def draw_F(fig, ax, curves, falff, margin, names, overlays):
    s = STYLE
    values, colors, sm, invert = color_scale(falff, margin)
    rois = s["auditory_rois"]
    tallest = max(curves[r][1].max() for r in rois)
    for row, r in enumerate(rois):
        x, y = curves[r]
        h = y / y.max() * s["ridge_height"] if s["ridge_scale"] == "equal" else y / tallest * s["ridge_height"]
        c = colors[r] if s["ridge_color"] == "by_value" else s["ridge_color"]
        ax.fill_between(x, row, row + h, color=c, alpha=s["ridge_fill_alpha"], lw=0)
        ax.plot(x, row + h, color=c, lw=s["ridge_line_width"])
    ax.set_yticks(range(len(rois)))
    ax.set_yticklabels([names[r] for r in rois])
    ax.set_ylim(-0.3, len(rois) - 1 + s["ridge_height"] + 0.25)
    style_axes(ax, s["f_xlim"], s["f_xticks"])
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(s["xlabel"])
    if "F" in s["colorbar_panels"]:
        add_colorbar(fig, ax, sm, invert)

def label(ax, letter, title):
    ax.text(-.04 / ax.get_position().width, 1.055, letter, transform=ax.transAxes, fontsize=11,
            fontweight='bold', va='bottom', ha='left')
    ax.set_title(title, loc='left', fontsize=8, pad=9)

def heldout_axis(ax, h, full_range=None, range_note=True):
    b = h['bins']
    ax.axhline(0, color='.6', lw=.6, zorder=0)
    ax.plot(b['mean_fALFF'], b['linear_regression'], color='#D55E00', ls='--', lw=1.25, label='Linear regression')
    ax.plot(b['mean_fALFF'], b['rational'], color='#0072B2', lw=1.25, label='Model')
    ax.errorbar(b['mean_fALFF'], b['observed'], yerr=b['observed_sem'], color='black', fmt='o-',
                ms=3, lw=1.25, capsize=0, label='Observed', zorder=3)
    ax.set(xlabel='fALFF', ylabel='rFCD peak deviation\nfrom ROI mean')
    ax.legend(frameon=False, fontsize=6.5, loc='upper left', handlelength=1.6)
    for line, key in zip(ax.lines[1:4], ('linear_regression', 'rational', 'observed')):
        np.testing.assert_array_equal(line.get_ydata(), b[key])
    if full_range is not None:
        low, high = full_range
        assert low <= b['mean_fALFF'].min() <= b['mean_fALFF'].max() <= high
        ax.set_xlim(np.floor(low * 100) / 100, np.ceil(high * 100) / 100)
        ax.set_xticks([low, .4, .5, high], ['0.328', '0.4', '0.5', '0.631'])
        ax.get_xticklabels()[-1].set_ha('right')
        for bound in full_range:
            ax.axvline(bound, color='.75', lw=.55, ls=':', zorder=0)
        if range_note:
            ax.text(.97, .045, f'Full-range fit\n{low:.3f}\u2013{high:.3f}', transform=ax.transAxes,
                    ha='right', va='bottom', fontsize=6.5, color='.25')

def render(cohort, data, out, formats):
    x, v = data["x"], data["v"]
    a_inputs = data["a_inputs"]
    full_range = data["provenance"]["model"]["fALFF_support"]
    range_note = False
    h = dict(bins=data['bins'][cohort])
    auditory_mean, auditory_sem, rois, names, curves, old_f, margin, overlays = a_inputs

    fig, ax = plt.subplots(figsize=(62/25.4, 56/25.4), layout='constrained')
    heldout_axis(ax, h, full_range, range_note)
    ax.set_title('Held-out prediction', loc='left', fontsize=8)
    stem = 'figure_7' if cohort == 'original20' else 'figure_7_additional40'
    for ext in formats:
        fig.savefig(out / f'{stem}_panel_C.{ext}', dpi=400, bbox_inches='tight', pad_inches=.04)
    plt.close(fig)

    fig = plt.figure(figsize=(180/25.4, 145/25.4))
    a = fig.add_axes([.075, .605, .23, .29])
    b = fig.add_axes([.415, .605, .23, .29])
    c = fig.add_axes([.755, .605, .23, .29])
    d = fig.add_axes([.14, .10, .34, .36])
    e = fig.add_axes([.625, .10, .34, .36])

    draw_A(fig, a, curves, old_f, margin, names, overlays)
    label(a, 'A', 'Regional correlations')
    a.set_xlabel('Within-ROI correlation', fontsize=7)
    _, _, sm, invert = color_scale(old_f, margin)
    cbax = a.inset_axes([.83, .56, .045, .38])
    cb = fig.colorbar(sm, cax=cbax, ticks=[.01, .1])
    cb.ax.minorticks_off()
    if invert:
        cb.ax.invert_yaxis()
    cb.ax.set_yticklabels(['0.01', '0.1'])
    cb.ax.set_title("$G'$", fontsize=7, pad=2)
    cb.ax.tick_params(labelsize=6, length=2, width=.5)
    cb.outline.set_linewidth(.5)

    b.scatter(x, v, s=9, color='.65', alpha=.65, lw=0)
    np.testing.assert_array_equal(b.collections[0].get_offsets(), np.column_stack([x, v]))
    r = np.corrcoef(x, v)[0, 1]
    b.text(.04, .97, f'r = {r:.2f}', transform=b.transAxes, fontsize=6.5, va='top')
    b.set(xlabel='Mean fALFF', ylabel='Mean rFCD peak')
    b.set_xticks([.35, .45, .55])
    b.xaxis.label.set_size(7)
    b.yaxis.label.set_size(7)
    label(b, 'B', '360 ROI means')

    heldout_axis(c, h, full_range, range_note)
    c.xaxis.label.set_size(7)
    c.yaxis.label.set_size(7)
    label(c, 'C', 'Held-out prediction')

    rows = np.arange(len(rois))
    d.barh(rows, auditory_mean, height=.8, color='#4C8DBF',
           xerr=auditory_sem, error_kw={'lw': .65, 'capsize': 0, 'ecolor': '.25'})
    d.set_yticks(rows, [names[q] for q in rois])
    d.set(xlim=(0, .62), ylim=(-.5, len(rois)-.3), xlabel='Mean fALFF')
    d.set_xticks([0, .2, .4, .6])
    d.tick_params(axis='y', length=0)
    label(d, 'D', 'Auditory-region fALFF')

    draw_F(fig, e, curves, old_f, margin, names, overlays)
    label(e, 'E', 'Auditory-region correlations')
    assert [t.get_text() for t in d.get_yticklabels()] == [t.get_text() for t in e.get_yticklabels()]
    for ax in (a, b, c, d, e):
        ax.tick_params(width=.65)
    for ext in formats:
        fig.savefig(out / f'{stem}.{ext}', dpi=400)
    plt.close(fig)
    return dict(cohort=cohort, cells=int(h['bins']['cells'].sum()), panel_B_pearson_r_360=float(r))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cohort', choices=['original20','additional40','both'], default='original20')
    p.add_argument('--output-dir', type=Path, default=ROOT / 'figures/figure_7')
    p.add_argument('--formats', default='png,svg,pdf')
    a = p.parse_args()
    formats = list(dict.fromkeys(s.strip() for s in a.formats.split(',') if s.strip()))
    if not formats or set(formats) - {'png','svg','pdf'}:
        p.error('--formats must select png,svg,pdf')
    data = load_data()
    configure_plotting()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    cohorts = ['original20','additional40'] if a.cohort == 'both' else [a.cohort]
    results = [render(c, data, a.output_dir, formats) for c in cohorts]
    record = dict(source_commit=data['provenance']['source_commit'],
        source_files_sha256=data['provenance']['source_files'],
        cohorts=results, range_note_shown=False, no_fit_prediction_or_rescoring=True,
        script_sha256=sha256(__file__),
        files_sha256={p.name:sha256(p) for p in sorted(a.output_dir.iterdir())
                      if p.suffix.lstrip('.') in formats and p.stem in {
                          stem for c in cohorts for stem in
                          (('figure_7' if c == 'original20' else 'figure_7_additional40'),
                           ('figure_7' if c == 'original20' else 'figure_7_additional40')+'_panel_C')}})
    (a.output_dir / 'verification.json').write_text(json.dumps(record, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(results, indent=2))

if __name__ == '__main__':
    main()
