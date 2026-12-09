"""Leak-free replacements for the global-average features in the IPL notebook.

Every feature for a match uses only matches played strictly *before* that match's date.
Drop-in: call add_leak_free_features(df) on the cleaned match table (one row per match,
columns: date, season, venue, team1, team2, toss_winner, winner), then evaluate with
temporal_split() instead of a random train_test_split.
"""
import numpy as np
import pandas as pd


def _prior_rate(df, key_cols, success, prior=0.5, strength=5):
    """Expanding, date-strict success rate per key, smoothed toward `prior` with `strength` pseudo-matches.
    Matches on the same date never see each other's results."""
    g = df.groupby(key_cols, sort=False)
    # cumulative counts up to and including each row, then remove everything on the same date
    tmp = df[key_cols + ['date']].copy()
    tmp['s'] = success.astype(float)
    tmp['n'] = 1.0
    day = tmp.groupby(key_cols + ['date'], sort=False)[['s', 'n']].sum()
    cum = day.groupby(level=list(range(len(key_cols)))).cumsum() - day  # strictly earlier dates
    cum = cum.reset_index()
    out = tmp[key_cols + ['date']].merge(cum, on=key_cols + ['date'], how='left')
    return ((out['s'] + prior * strength) / (out['n'] + strength)).values, out['n'].values


def add_leak_free_features(df):
    df = df.sort_values(['date']).reset_index(drop=True).copy()
    # long format: one row per (match, team) so each team's history includes home and away fixtures
    long = pd.concat([
        pd.DataFrame({'match': df.index, 'date': df.date, 'venue': df.venue, 'team': df.team1,
                      'won': df.winner == df.team1, 'toss': df.toss_winner == df.team1}),
        pd.DataFrame({'match': df.index, 'date': df.date, 'venue': df.venue, 'team': df.team2,
                      'won': df.winner == df.team2, 'toss': df.toss_winner == df.team2}),
    ]).sort_values(['date', 'match']).reset_index(drop=True)

    long['venue_winpct'], long['venue_n'] = _prior_rate(long, ['team', 'venue'], long['won'])
    long['overall_winpct'], _ = _prior_rate(long, ['team'], long['won'])
    tw = long[long['toss']].copy()
    tw['toss_conv'], _ = _prior_rate(tw, ['team'], tw['won'])
    long = long.merge(tw[['match', 'team', 'toss_conv']], on=['match', 'team'], how='left')
    long['toss_conv'] = long.groupby('team')['toss_conv'].ffill().fillna(0.5)

    t1 = long.merge(df[['team1']].rename_axis('match').reset_index(), left_on=['match', 'team'], right_on=['match', 'team1'])
    t2 = long.merge(df[['team2']].rename_axis('match').reset_index(), left_on=['match', 'team'], right_on=['match', 'team2'])
    t1 = t1.set_index('match').loc[df.index]; t2 = t2.set_index('match').loc[df.index]
    df['venue_winpct_diff'] = t1['venue_winpct'].values - t2['venue_winpct'].values
    df['strength_diff'] = t1['overall_winpct'].values - t2['overall_winpct'].values
    df['team1_toss_winrate'] = t1['toss_conv'].values
    df['venue_matches_team1_prior'] = t1['venue_n'].values
    df['venue_matches_team2_prior'] = t2['venue_n'].values
    return df


def temporal_split(df, test_seasons=(2022, 2023, 2024)):
    """Train on earlier seasons, test on the latest ones: mirrors predicting next season's matches."""
    year = pd.to_datetime(df['date']).dt.year  # 'season' mixes formats such as 2007/08, so use the match date
    test = year.isin(test_seasons)
    return df[~test], df[test]
