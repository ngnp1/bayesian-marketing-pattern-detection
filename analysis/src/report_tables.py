"""Build report numbers and tables from evaluated outputs, without fitting."""
import json
from pathlib import Path

import h5netcdf
import numpy as np
import pandas as pd


LABELS = {'normal': 'Gaussian', 'student': 'Student-$t$',
          'normal_wide': 'Gaussian, wider priors', 'student_wide': 'Student-$t$, wider priors'}
PREFIX = {'normal': 'G', 'student': 'T', 'normal_wide': 'GW', 'student_wide': 'TW'}


def main():
    summary = json.loads(Path('results/summary.json').read_text())
    output = Path('report')
    output.mkdir(exist_ok=True)
    commands = []

    def macro(name, value):
        commands.append('\\newcommand{\\'+name+'}{'+str(value)+'}')

    for name, prefix in PREFIX.items():
        detection = summary['detection'][name]
        forecast = summary['forecast'][name]
        diagnostic = json.loads(Path(f'results/{name}/diagnostics.json').read_text())
        macro(prefix+'Alerts', detection['alerts'])
        macro(prefix+'Misses', detection['false_negatives'])
        macro(prefix+'Recall', f"{100*detection['recall']:.0f}\\%")
        macro(prefix+'EffectCoverageCount', detection['material_effect_intervals_covered'])
        macro(prefix+'DateCoverageCount', detection['true_alert_date_intervals_covered'])
        macro(prefix+'ForecastScore', f"{forecast['log_predictive_density_sum']:.1f}")
        macro(prefix+'ForecastMCSE', f"{forecast['log_score_mcse']:.2f}")
        macro(prefix+'RMSE', f"{forecast['log_rmse']:.3f}")
        macro(prefix+'Coverage', f"{100*forecast['predictive_90_coverage']:.1f}\\%")
        macro(prefix+'ChainScoreRange', f"{forecast['chain_log_score_range']:.2f}")
        macro(prefix+'Rhat', f"{diagnostic['free_max_rhat']:.3f}")
        macro(prefix+'BulkESS', f"{diagnostic['free_min_bulk_ess']:.0f}")
        macro(prefix+'TailESS', f"{diagnostic['free_min_tail_ess']:.0f}")
        macro(prefix+'ConstantWeights', diagnostic['constant_change_weights'])
        parameters = pd.read_csv(f'results/{name}/parameter_summary.csv', index_col=0)
        derived = parameters.loc[parameters.index.str.startswith('change_weight')].dropna(subset=['r_hat'])
        macro(prefix+'DerivedRhat', f"{derived.r_hat.max():.3f}")
        macro(prefix+'DerivedBulkESS', f"{derived.ess_bulk.min():.0f}")
        edge = parameters.loc['change_weight[FI_Google_Search]']
        macro(prefix+'EdgeProbability', f"{edge['mean']:.3f}")
        macro(prefix+'EdgeMCSE', f"{edge.mcse_mean:.4f}")
        with h5netcdf.File(f'results/{name}/posterior.nc', 'r') as posterior:
            prevalence = np.asarray(posterior.groups['posterior'].variables['p'][:]).ravel()
        prevalence_lower, prevalence_median, prevalence_upper = np.quantile(prevalence, [.05, .5, .95])
        macro(prefix+'PrevalenceMedian', f'{prevalence_median:.3f}')
        macro(prefix+'PrevalenceLower', f'{prevalence_lower:.3f}')
        macro(prefix+'PrevalenceUpper', f'{prevalence_upper:.3f}')
        practical = summary['practical_probability_diagnostics'][name]
        macro(prefix+'MaxProbabilityMCSE', f"{practical['max_alert_direction_mcse']:.4f}")
        if name in ['normal', 'student']:
            sensitivity = summary['sensitivity'][name]
            macro(prefix+'MaxPriorDifference', f"{sensitivity['max_abs_p_material_difference']:.3f}")
            macro(prefix+'MaxRatioPriorDifference', f"{sensitivity['max_abs_ratio_median_difference']:.3f}")
    comparison = summary['comparison']['student_minus_normal']
    macro('ScoreDifference', f"{comparison['difference_total']:.0f}")
    macro('ScoreDifferenceSE', f"{comparison['standard_error_series_blocks']:.0f}")
    macro('ScoreDifferenceMCSE', f"{comparison['difference_mcse']:.2f}")
    macro('ScoreDifferenceDaily', f"{comparison['difference_per_observation']:.3f}")
    macro('SeriesImproved', comparison['series_with_positive_difference'])

    normal_scores = pd.read_csv('results/forecast_scores_normal.csv').set_index('series')
    student_scores = pd.read_csv('results/forecast_scores_student.csv').set_index('series')
    gains = (student_scores.log_predictive_density_sum
             - normal_scores.log_predictive_density_sum.reindex(student_scores.index))
    if gains.isna().any() or not np.isclose(gains.sum(), comparison['difference_total'], rtol=1e-10):
        raise ValueError('Per-series score files disagree with the reported comparison.')
    top_two = gains.nlargest(2)
    macro('TopScoreGain', f'{top_two.iloc[0]:.1f}')
    macro('SecondScoreGain', f'{top_two.iloc[1]:.1f}')
    macro('TopTwoScoreGain', f'{top_two.sum():.1f}')
    macro('TopTwoScoreShare', f'{100*top_two.sum()/gains.sum():.1f}\\%')

    event_frames = {}
    for model, prefix in [('normal', 'G'), ('student', 'T'), ('normal_wide', 'GW'), ('student_wide', 'TW')]:
        events = pd.read_csv(f'results/events_{model}.csv', keep_default_na=False).set_index('series')
        event_frames[model] = events
        for series, short in [('US_TV', 'USTV'), ('AT_Google_Discovery', 'ATDiscovery')]:
            row = events.loc[series]
            probability = max(row.p_up, row.p_down)
            macro(prefix+short+'Probability', f'{probability:.3f}')
            macro(prefix+short+'MCSE', f'{row.p_alert_direction_mcse:.4f}')
        if model in ['student', 'student_wide']:
            row = events.loc['AT_Google_Search']
            macro(prefix+'ATSearchRatioMedian', f'{row.effective_ratio_median:.3f}')
            macro(prefix+'ATSearchRatioLower', f'{row.effective_ratio_q05:.3f}')
            macro(prefix+'ATSearchRatioUpper', f'{row.effective_ratio_q95:.3f}')
            macro(prefix+'ATSearchAnyProbability', f'{row.p_change:.3f}')

    for model, prefix in [('normal', 'G'), ('student', 'T')]:
        main = event_frames[model][['p_up', 'p_down']].max(axis=1)
        wide = event_frames[model+'_wide'][['p_up', 'p_down']].max(axis=1).reindex(main.index)
        macro(prefix+'MaxAlertShift', f'{100*(wide-main).abs().max():.2f}')

    ppc = pd.read_csv('results/ppc_checks.csv').set_index(['model', 'statistic'])
    for model, prefix in [('normal', 'G'), ('student', 'T')]:
        for statistic, short, decimals in [('central_90_width', 'Width', 3),
                                           ('maximum_abs_residual', 'Maximum', 2),
                                           ('fraction_abs_residual_gt_0.5', 'TailFraction', 4)]:
            row = ppc.loc[(model, statistic)]
            for key, suffix in [('observed_median', 'Observed'), ('replicated_median', 'Replicated'),
                                ('replicated_q05', 'Lower'), ('replicated_q95', 'Upper')]:
                macro(prefix+short+suffix, f'{row[key]:.{decimals}f}')
    (output/'numbers.tex').write_text('\n'.join(commands)+'\n')

    def table(filename, specification, header, rows):
        text = ('\\begin{tabular}{'+specification+'}\n\\toprule\n'+header+' \\\\\n\\midrule\n'
                +' \\\\\n'.join(' & '.join(str(x) for x in row) for row in rows)
                +' \\\\\n\\bottomrule\n\\end{tabular}\n')
        (output/filename).write_text(text)

    rows = []
    for name, label in LABELS.items():
        d = json.loads(Path(f'results/{name}/diagnostics.json').read_text())
        rhat = f"{d['free_max_rhat']:.3f}"
        if d['free_max_rhat'] >= 1.01:
            rhat = '\\textbf{'+rhat+'}'
        rows.append([label, rhat, f"{d['free_min_bulk_ess']:.0f}", f"{d['free_min_tail_ess']:.0f}",
                     d['divergences'], d['max_tree_depth'], f"{d['min_bfmi']:.2f}"])
    table('diagnostic_table.tex', 'lrrrrrr',
          'Fit & Max $\\widehat R$ & Min bulk ESS & Min tail ESS & Div. & Depth & E-BFMI', rows)

    rows = []
    for name, label in [('baseline', 'Median-ratio rule'), *LABELS.items()]:
        d = summary['baseline'] if name == 'baseline' else summary['detection'][name]
        rows.append([label, d['alerts'], d['true_positives'], d['false_positives'], d['false_negatives'],
                     f"{100*d['precision']:.0f}\\%", f"{100*d['recall']:.0f}\\%"])
    table('detection_table.tex', 'lrrrrrr', 'Method & Alerts & TP & FP & FN & Precision & Recall', rows)

    rows = []
    cases = [('student', series) for series in ['CH_Google_Search', 'AT_Facebook', 'US_TV',
                                               'AT_Google_Discovery', 'AT_Google_Search']]
    cases += [('normal', 'FI_Google_Search'), ('student', 'FI_Google_Search')]
    for model, series in cases:
        event = event_frames[model].loc[series]
        probability = max(event.p_up, event.p_down)
        probability_text = '$>0.999$' if probability > .999 else (
            '$<0.001$' if probability < .001 else f'${probability:.3f}$')
        ratio_text = (f'${event.effective_ratio_median:.3f}'
                      f'\\,[{event.effective_ratio_q05:.3f}, {event.effective_ratio_q95:.3f}]$')
        if str(event.alert).lower() == 'true':
            date_text = (f'${float(event.conditional_tau_median):.0f}'
                         f'\\,[{float(event.conditional_tau_q05):.0f}, '
                         f'{float(event.conditional_tau_q95):.0f}]$')
        else:
            date_text = '--'
        market, channel = series.split('_', 1)
        rows.append([market+' / '+channel.replace('_', ' '), LABELS[model],
                     probability_text, ratio_text, date_text])
    table('posterior_cases_table.tex', 'llrrr',
          'Series & Model & $\\max(q^+,q^-)$ & Ratio [90\\% interval] & Day [90\\% interval]', rows)

    rows = []
    for name, label in LABELS.items():
        f = summary['forecast'][name]
        rows.append([label, f"{f['log_predictive_density_sum']:.1f}", f"{f['log_score_mcse']:.1f}", f"{f['log_rmse']:.3f}",
                     f"{100*f['predictive_90_coverage']:.1f}\\%", f"{f['predictive_90_mean_log_width']:.3f}"])
    table('forecast_table.tex', 'lrrrrr',
          'Fit & Log score & MCSE & Log RMSE & 90\\% coverage & Mean width', rows)

    prior = pd.read_csv('results/prior_checks.csv').set_index('model')
    rows = []
    for name, label in LABELS.items():
        r = prior.loc[name]
        rows.append([label, f"[{r.median_pointwise_ratio_q005:.3g}, {r.median_pointwise_ratio_q995:.3g}]",
                     f"{100*r['probability_ratio_outside_0.1_to_10']:.2f}\\%"])
    table('prior_table.tex', 'lrr', 'Fit & Typical pointwise 99\\% bounds & Outside [0.1,10]', rows)

    code = Path('src/models.py').read_text()
    body = code[code.index('def build_model('):code.index('\n\ndef log_density(')]
    (output/'model_listing.tex').write_text('\\begin{lstlisting}\n'+body+'\n\\end{lstlisting}\n')
    print('Updated report numbers, six tables, and the model listing.')


if __name__ == '__main__':
    main()
