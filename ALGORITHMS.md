# Scoring and Similarity Algorithms

This document specifies the four core quantitative systems in the backend:

1. **PFV / APFV** — a single-number quality score for a player's statistical profile.
2. **NBA-to-NBA similarity** — the `similar_players` lists in `player_profiles.json`.
3. **Prospects** — pre-draft generated points, the NBA projection, and the `similar_nba_players` comps attached to draft prospects.
4. **Lineup synergy** — the synergy score, style vector, and historical-lineup matching for custom five-man units.
5. **Possession Value Added** — a possession-ledger winning proxy with scoring split by shot type and play type (§5), plus the PBP-backed advanced profile (§6).

Sources of truth: `app/analytics/player_profiles/archetypes.py`, `app/analytics/player_profiles/similarity.py`, `app/pipelines/prospects_pipeline.py`, `app/analytics/lineup_synergy.py`, and the tuner `app/scratch/tune_points.py`.

---

## 1. PFV and APFV

PFV and APFV are a player's single-number quality scores. For established NBA players they measure **impact** and **versatility** (§1.1–1.2), engineered so the leaderboard correlates with plus-minus impact estimators (LEBRON, RAPTOR, RAPM). A legacy *polygon* PFV (§1.4) remains in code but no longer feeds similarity: NBA-to-NBA caliber (§2.3) and the prospect quality axis (§3.2) both moved to generated points on 2026-12-21.

### 1.1 PFV — impact and versatility

Built in `archetypes.py::calculate_impact_pfv`. The foundation is the **global** (cross-position) percentile of each playstyle axis, rescaled to $p \in [0,1]$. Global rather than position-relative percentiles preserve absolute caliber — a center is measured against the whole league, not only other centers.

Each percentile is first shrunk toward the median by a sample-size credibility $c = \min\!\left(1,\sqrt{\text{career minutes}/2500}\right)$ (so roughly one full starter season earns full credibility, and an impactful rookie's rates are largely trusted while fractional-season samples regress):

$$\tilde p = 0.5 + c\,(p - 0.5),$$

so gaudy per-36 lines on tiny samples regress to average.

From the shrunk percentiles, five intermediate skills are derived (efficiency-gating ensures volume only counts when it is efficient; the defense axis is an OR-gate so a player can be elite through steals *or* blocks):

$$\begin{aligned}
\text{scoring} &= p_{\text{pts}}\,(0.55 + 0.45\,p_{\text{ts}}) & \text{(volume gated by efficiency)}\\
\text{playmaking} &= 0.6\,p_{\text{ast}} + 0.4\,p_{\text{ast\%}}\\
\text{spacing} &= p_{\text{3pa}}\,(0.4 + 0.6\,p_{\text{efg}}) & \text{(volume gated by accuracy)}\\
\text{ball security} &= 1 - p_{\text{tov}}\\
\text{defense} &= 1 - (1 - p_{\text{stl}})(1 - p_{\text{blk}}) & \text{(steals OR blocks)}
\end{aligned}$$

**Impact** is a box-weighted sum whose loadings mirror box plus-minus structure — scoring and playmaking lead, and steals outweigh blocks (steals correlate more strongly with RAPM):

$$I = 0.32\,\text{scoring} + 0.18\,\text{playmaking} + 0.08\,p_{\text{ts}} + 0.09\,p_{\text{reb}} + 0.12\,p_{\text{stl}} + 0.07\,p_{\text{blk}} + 0.08\,\text{spacing} + 0.06\,\text{ball security}.$$

**Versatility** is the geometric mean of five macro-skills — a *no-weakness* breadth measure (one weak axis drags the whole product down), where

$$\text{creation} = 0.5\max(\text{scoring}, \text{playmaking}) + 0.5\,(0.6\,\text{scoring} + 0.4\,\text{playmaking}),$$

$$V = \left(\text{creation}\cdot p_{\text{ts}}\cdot \text{defense}\cdot p_{\text{reb}}\cdot \text{spacing}\right)^{1/5}.$$

PFV blends the two, impact-dominant:

$$\mathrm{PFV} = I^{0.72}\,V^{0.28} \in [0, 1].$$

A balanced two-way star (Jokić, LeBron) scores high on both terms; a one-dimensional specialist scores on impact but is held back on versatility; a low-usage efficient role player scores on neither. The OR-gate defense and global percentiles together stop balanced bigs from out-scoring more impactful perimeter creators.

### 1.2 APFV — workload and longevity

Built in `archetypes.py::calculate_impact_apfv_batch`. PFV is a rate-quality score; APFV layers on workload and longevity, then ranks across the **entire** pool. The adjusted value scales PFV by a factor that blends per-game role with a *saturating* career-volume term $\ell$ (`archetypes.py::longevity_factor`):

$$\text{adj} = \mathrm{PFV}\cdot\left(\frac{\text{mpg percentile}}{100}\right)^{0.50}\cdot \ell^{0.25}, \qquad
\ell = \min\!\left(1,\; \sqrt{\frac{\text{career minutes}}{4000}}\right).$$

The longevity term is a **light small-sample gate, not a compiler's reward**: $\ell$ saturates at $1$ after roughly a full starter season (4000 minutes) and enters with a small exponent ($0.25$), so it only damps fractional-season samples. Rate quality (PFV, now trusted after one full season via the §1.1 credibility) and per-game role (mpg) drive the ordering; a single impactful rookie season is therefore enough to earn a high APFV, while a top-PFV young star is no longer buried beneath a long-career compiler. (An earlier version ranked on raw career-minutes *percentile* raised to $0.60$, which scaled linearly with accumulation and pushed impactful rookies far down the board.) APFV is the global rank of $\text{adj}$ with a gentle top-end curve, capped at $0.99$:

$$\mathrm{APFV} = 0.99\left(\frac{\#\{j: \text{adj}_j \le \text{adj}\}}{n}\right)^{1.2}.$$

Ranking over a single pool (not by height bucket) preserves absolute, cross-position impact ordering, so the leaderboard reads like an impact-metric ranking rather than a best-per-position one. As with any box-derived metric, players whose value is mostly non-box (e.g., pure rim-protecting or screen-and-roll-gravity bigs) sit somewhat below their RAPM reputation — the known box-vs-RAPM gap.

**Per-season APFV** uses exactly this computation with the pool set to a single season's players (within-season percentiles, season credibility) — it is what the profile-page season selector shows (`season_profiles.py::build_season_bundle`).

**Career APFV** (the number on the default career profile) is **not** a separate ranking of career-aggregate rates. It is the **minutes-weighted mean of the player's per-season APFVs** (`season_profiles.py::career_apfv_from_seasons`):

$$\mathrm{APFV}_{\text{career}} = \frac{\sum_s \mathrm{APFV}_s \cdot \mathrm{MIN}_s}{\sum_s \mathrm{MIN}_s}.$$

Because it is a weighted average of the season values, a player's career APFV always lies within the range of their actual seasons — **it can never exceed their best season** — and sits on the same scale as the season selector. Ranking career-aggregate rates against the all-career pool (the previous approach) inflated efficient, low-usage role players: their smoothed career per-36 line ranked elite globally even though no single season did, producing a career APFV above every individual season and disagreeing with both the season values and the position-relative radar (§1.3). The minutes weighting also keeps the metric impact- rather than longevity-centric — a player with one dominant season scores near that season, while many mediocre seasons average out low. Players with no season-feature rows fall back to the career-aggregate ranking above.

**Prospects.** Pre-draft players use the same impact + versatility PFV (§1.1), with percentiles taken within the combined current-plus-historical prospect population (`ast_pct` and `tov` are unavailable pre-draft and default to neutral). Longevity does not apply, so in place of the career-volume term the adjusted value applies three multiplicative translatability dampers on *raw* values — minutes, games played, and efficiency (`archetypes.py::calculate_prospect_impact_adjusted_pfv`):

$$\text{adj} = \mathrm{PFV}\cdot f_{\text{mpg}}\cdot f_{\text{gp}}\cdot f_{\text{eff}}, \quad
f_{\text{mpg}} = \left[\min\!\left(\tfrac{\text{MPG}}{24}, 1\right)\right]^{1.4},\;
f_{\text{gp}} = \left[\min\!\left(\tfrac{\text{GP}}{25}, 1\right)\right]^{0.5},\;
f_{\text{eff}} = \min\!\left(\tfrac{\mathrm{TS\%}}{0.60}, 1\right)$$

($f_{\text{gp}}, f_{\text{eff}}$ default to 1 when GP or TS% is 0). Prospect APFV is then a height-bucketed rank with raw anchor (the normalization described in §1.4, curve exponent 2.2, anchor 0.50) across the combined prospect population. Prospect pages and the draft board now show the generated-points projection of §3.0 instead; this APFV is kept only in the stored prospect files.

### 1.3 Displayed playstyle metrics

`playstyle_metrics` (via `style_summary`) carries, per axis, the raw per-36 value and a **global** (cross-position), credibility-shrunk percentile — the same basis PFV/APFV is built on (§1.1). A skill a player is *not* known for therefore reads low in absolute terms: a small guard's blocks/rebounds sit in the 30s-40s, not the 80s-90s they reached when ranked only against other guards (height-bucketing simultaneously inflated their weak axes and suppressed their real ones — e.g. assists). `tov_per36` is inverted so a high percentile always reads as "good." Percentiles are shrunk toward the median by the player's sample-size credibility ($\min(1,\sqrt{\text{career minutes}/5000})$), so this is the position-agnostic, sample-adjusted view APFV scores on — keeping the per-stat tiles and the radar consistent with APFV. Season-scoped profiles (`season_profiles.py::build_season_bundle`) carry the same, ranked within the single season (season credibility threshold 1500 minutes).

**Fingerprint radar (skill ratings).** The six spokes of the radar are *not* plotted as these raw percentiles. An equal-area hexagon of raw percentiles cannot track an impact-weighted APFV (a pure scorer has two strong axes and an otherwise empty radar yet a high APFV), which made radar area and APFV visibly disagree. Instead the client (`PlayerProfile.jsx::radarData`) plots a **skill rating** that recenters these global percentiles on the player's APFV while preserving shape. With raw axis percentiles $p_i$, their mean $\bar p$, the player's $\mathrm{APFV}\in[0,100]$, and a shape-contrast $k = 0.75$:

$$\text{rating}_i = \mathrm{clip}\!\left(\mathrm{APFV} + k\,(p_i - \bar p),\; 0,\; 100\right).$$

The six ratings average to APFV (exactly, absent clipping), so **two players with the same APFV cover the same area**; the *shape* still reflects relative strengths (which skills stand out among like-sized peers). The same transform runs for career and season radars (recentering on the respective APFV). Because the displayed value is no longer a percentile, the tooltip labels it a "skill rating," not a percentile.

### 1.4 Legacy polygon PFV (caliber axes)

Retained in `archetypes.py::calculate_pfv` / `calculate_adjusted_pfv` / `calculate_apfv` / `calculate_apfv_batch[_by_height]`, and no longer used by similarity: the NBA-to-NBA caliber axis (§2.3) and the prospect quality axis (§3.2) both moved to generated points on 2026-12-21. (The `apfv` rank normalization below is still shared by the stored prospect APFV.)

**Polygon PFV** measures the area of a player's six-axis radar polygon ($pts, reb, ast, blk, stl, ts$ as percentile radii $r_i$) relative to its maximum:

$$\mathrm{PFV}_{\text{poly}} = \frac{\sum_{i=1}^{6} r_i\, r_{(i \bmod 6)+1}}{6} \in [0, 1].$$

Because adjacent axes multiply, it rewards *balance* (the property the §1.1 model deliberately reweights toward impact for the headline score).

**Adjusted polygon PFV** is workload-adjusted, by population. NBA players: $\mathrm{PFV}_{\text{poly}}\cdot(\text{mpg percentile}/100)^{1.5}$. Prospects (pre-draft statistics only) use three multiplicative dampers on raw values:

$$\mathrm{PFV}_{\text{poly}} \cdot f_{\text{mpg}} \cdot f_{\text{gp}} \cdot f_{\text{eff}}, \quad
f_{\text{mpg}} = \left[\min\!\left(\tfrac{\text{MPG}}{24}, 1\right)\right]^{1.4},\;
f_{\text{gp}} = \left[\min\!\left(\tfrac{\text{GP}}{25}, 1\right)\right]^{0.5},\;
f_{\text{eff}} = \min\!\left(\tfrac{\mathrm{TS\%}}{0.60}, 1\right)$$

($f_{\text{gp}}, f_{\text{eff}}$ default to 1 when GP or TS% is 0). The absolute floors prevent small-sample stat-stuffing.

**Normalization.** The adjusted value $v$ is ranked against a population: $\text{rank\_score} = (\#\{v_j \le v\}/n)^{c}$, $c = 1.5$. With a raw anchor $a$, $\mathrm{APFV} = 0.99\sqrt{\text{rank\_score}\cdot\mathrm{clip}(v/a, 0, 1)}$; otherwise $\mathrm{APFV} = 0.99\cdot\text{rank\_score}$, capped at $0.99$. Ranking is either global (`calculate_apfv_batch`) or partitioned by height bucket (`calculate_apfv_batch_by_height`):

| Bucket | Height |
|---|---|
| guard | under 6'4" (< 76 in) |
| wing | 6'4" – 6'8" (76–80 in) |
| big | over 6'8" to under 7'0" (81–83 in) |
| center | 7'0" and over (≥ 84 in) |

---

## 2. NBA-to-NBA similarity

Career lists are built in `analytics/player_profiles/similarity.py::build_career_similarity_index` and season lists in `season_similarity.py::similar_seasons_index`. Both read the same features from `similarity_features.py`. For each pair $(i, j)$ the composite score is a product of soft affinity terms, so any one term can veto an otherwise close match:

$$S(i, j) = A_{\text{play}} \cdot A_{\text{size}} \cdot A_{\text{caliber}} \cdot A_{\text{era}} \cdot A_{\text{role}} \cdot A_{\text{arch}}.$$

Each player's top $k = 10$ career scores become their `similar_players` list in `player_profiles.json`. Season lists keep 4.

### 2.1 Playstyle affinity (rebuilt 2026-12-21)

Forty-one features, each a percentile in $[0, 1]$, in eight groups:

| Group | Features | Available from | Group weight |
|---|---|---|---|
| Box | pts, reb, ast, blk, stl, tov per 36; 3PA rate, FTA rate, TS%, eFG%, assist %, minutes per game | 1996-97 | 1.0 × per-feature weights $(1.0, 1.9, 1.7, 1.6, 1.2, 0.5, 1.9, 1.1, 0.7, 0.6, 2.1, 0.6)$ |
| Shot profile | rim rate, mid-range rate, short mid-range rate, unassisted share of makes, fast-break share of points | 1996-97 | 1.0 |
| Creation | usage, self-created share | 1996-97 | 1.0 |
| Rebounding | offensive and defensive rebound rate | 1996-97 | 1.5 |
| Defense | rim points saved, deflections, charges | 2013-14 / 2015-16 | 1.0 |
| Passing | hockey assists | 2013-14 | 1.0 |
| Tracking | drives per 36, dribbles per touch, pull-up share, touches per 36, screen assists per 36, corner-three share | 2013-14 | 1.0 |
| Play types | share of possessions in each of the ten Synergy play types | 2015-16 | 1.0 |

Seasons rank each feature within that season's rotation pool. The advanced-metric features use the stabilized percentiles from the advanced profile. A player with any play-type data has 0 for the play types where they didn't qualify, since the shares sum to 100%. Careers use the advanced profile's career percentiles, with minutes-weighted (shot profile: attempt-weighted; play types: possession-weighted) career averages ranked across the career pool.

**Missing data.** A feature counts only when both players have it, and the distance is the weighted mean over those shared features, rescaled to the old 17-feature scale:

$$d_{\text{play}}(i,j) = \sqrt{W_{\text{ref}} \cdot \frac{\sum_k m_{ik} m_{jk} w_k^2 (x_{ik} - x_{jk})^2}{\sum_k m_{ik} m_{jk} w_k^2}}, \qquad A_{\text{play}} = \exp\!\left(-\frac{d_{\text{play}}}{\beta}\right), \quad \beta = 2.2,$$

where $m$ marks a present feature and $W_{\text{ref}} = \sum w^2$ over the twelve box and five shot features. So a 1998 season is compared with a 2024 season on what both have, and the missing tracking data neither pulls them together nor pushes them apart.

**Validation.** Test: each rotation player-season is matched against the next season's rotation players, and the score is where the player's own next season ranks (mean reciprocal rank, 1996-97 through 2026-27). Group weights were tuned by coordinate search on odd-numbered seasons and checked on even-numbered ones (0.760 to 0.761, so the weights generalize but tuning barely matters; equal weights are near optimal). Dropping any group lowers the score: box −0.140, shot profile −0.056, play types −0.017, rebounding −0.008, defense −0.007, tracking −0.007, creation −0.004, passing −0.001.

| Style only (no caliber) | MRR, 1996-97 to 2012-13 | MRR, 2015-16 on |
|---|---|---|
| Old 17 features | 0.749 | 0.697 |
| New 41 features | 0.759 | 0.797 |

### 2.1b Season comparisons across every season

`?season=` views compare that player-season against every rotation player-season since 1996-97, not just the same season. Rotation means at least 1000 minutes, scaled down for a season in progress. Each feature is ranked within its own season, so a 1999 season and a 2024 season are compared by where each stood in its own league. Each comparison player appears once, at their closest season, and the payload carries that `season`. Scores are computed in blocks of 512 query rows with matrix products, so all 15,051 lists build in about 9 seconds and ship precomputed in `player_indexes.json.gz` (`similar_seasons`). Display normalizer 1.47.

### 2.2 Size affinity

Gaussian kernels on height $h$ (inches, $\sigma_h = 12$) and weight $m$ (lbs, $\sigma_m = 36$), combined and softened by a fourth root so playstyle dominates:

$$A_{\text{size}} = \left[
\exp\!\left(-\frac{(h_i - h_j)^2}{2\sigma_h^2}\right) \cdot
\exp\!\left(-\frac{(m_i - m_j)^2}{2\sigma_m^2}\right)
\right]^{1/4}.$$

A six-inch height mismatch costs roughly 12 percent.

### 2.3 Caliber affinity (rebuilt 2026-12-21)

$q \in [0,1]$ is the player's generated-points percentile (§5.1): for seasons, the role-adjusted rank in that season's rotation pool; for careers, the rank in the ≥ 3000-minute career pool. It replaced the legacy polygon PFV, which was built from the same box stats as the playstyle features and so mostly repeated them. With $\sigma_q = 0.55$:

$$A_{\text{caliber}} = \exp\!\left(-\frac{(q_i - q_j)^2}{2\sigma_q^2}\right).$$

The sigma was picked against the old setup on two measures: self-retrieval (above, with caliber on) and the mean gap in generated-points percentile between a season and its four closest same-season comps.

| Setup | Top-4 value gap | MRR, 1996-97 to 2012-13 | MRR, 2015-16 on |
|---|---|---|---|
| Old features, polygon caliber, $\sigma = 0.35$ | 14.6 pts | 0.637 | 0.624 |
| New features, value caliber, $\sigma = 0.35$ | 6.4 pts | 0.601 | 0.638 |
| New features, value caliber, $\sigma = 0.55$ | 9.0 pts | 0.690 | 0.731 |
| New features, value caliber, $\sigma = 1.0$ | 13.5 pts | 0.752 | 0.792 |

At 0.55 comps are closer in value and in style than before. Known career pairs mostly moved up: Gobert and DeAndre Jordan went from 4th and 5th in each other's lists to 1st and 1st, Kidd and Rondo from outside the top 60 to 23rd and 26th, Klay Thompson and Ray Allen from 28th and 56th to 17th and 40th, Kawhi Leonard and Paul George from 4th and 6th to 3rd and 3rd. Jokić and Sabonis slipped from 7th and 31st to 13th and 46th.

### 2.4 Cross-era reward

With $\Delta t = |{\text{first season}}_i - {\text{first season}}_j|$ in years and timescale $\tau = 14$:

$$A_{\text{era}} = 1 + 0.10\left(1 - e^{-\Delta t / \tau}\right) \in [1.0,\, 1.10].$$

This is a reward, not a penalty: same-year pairs get $1.0$ and distant eras approach $1.10$, diversifying lists that would otherwise be dominated by same-era statistical correlation.

### 2.5 Role and archetype bonuses

$$A_{\text{role}} = \begin{cases} 1.07 & \text{same assigned role} \\ 1.0 & \text{otherwise} \end{cases}
\qquad
A_{\text{arch}} = 1 + 0.18 \cdot |\,\mathcal{A}_i \cap \mathcal{A}_j\,|$$

where $\mathcal{A}_i$ is player $i$'s set of box-score archetypes. Shared archetypes ("high-volume creator", "rebounding defender", ...) cluster concept groups multiplicatively.

### 2.6 Display score

Raw composites fall roughly in $[0, 1.6]$ (the multiplicative bonuses exceed 1). The displayed percentage is

$$\text{display} = 78.0 \cdot \left[\mathrm{clip}\!\left(\frac{S}{1.19},\, 0,\, 1\right)\right]^{2.0},$$

a soft ceiling at 78 so only true-twin pairs read at the top and typical top-10 entries land in the 40–70 range. The normalizer (1.19 for careers, 1.47 for seasons) is set so the median top match stays where it was before the 2026-12-21 rebuild (careers 43, seasons 35); `lineup_synergy` reads these percentages.

---

## 3. Prospects: generated points, projection and NBA comparisons

### 3.0 Prospect generated points and NBA projection (added 2026-12-21)

Built in `analytics/prospect_model.py` and `pipelines/prospect_model_pipeline.py`. Rebuild with `scripts/build_prospect_model.py [--refresh-current]`; it writes `data/static/prospect_model.json.gz`, which `GET /draft/{id}` serves as `generated_value`, `projection`, `outcome`, `value_map` and `projection_meta`, and `GET /draft/prospects` serves as `projection`, `rotation_chance`, `generated_per36` and `generated_percentile`. A prospects pipeline `run()` rebuilds the model and recomputes comps after a scrape. The radar-based prospect APFV no longer feeds anything prospect pages show.

**Input season.** The final pre-draft season row from the prospect's RealGM profile (age, games, minutes, points, shots, offensive and defensive rebounds, assists, steals, blocks, turnovers, fouls). Historical classes are read from the `data/historical/players` cache; the current class is fetched into the same cache (links in `data/historical/current_class_{year}_links.json`). Coverage: 1,181 of 1,193 drafted prospects from 2007–26 and 97 of 97 in the current class.

**Ledger.** The NBA possession ledger (§5.1) applied to that season. The average possession value $\mathrm{ppp}$ is the draft class's own points per possession, and every credit uses the NBA constants:

| Skill | Parts (per 36) |
|---|---|
| Scoring | volume $(\mathrm{ppp}-b)\,s$, efficiency $\mathrm{PTS}-\mathrm{ppp}\,s$, with $s=\mathrm{FGA}+0.44\,\mathrm{FTA}$ and $b$ the usage-relieved break-even |
| Playmaking | assists $0.75\,\mathrm{ppp}\,\mathrm{AST}$ (no hockey assists pre-draft) |
| Rebounding | offensive $0.5\,\mathrm{ppp}\,\mathrm{OREB}$, defensive $0.25\,\mathrm{ppp}\,\mathrm{DREB}$ |
| Defense | blocks and steals $\mathrm{ppp}$ each, fouls $-0.5\,\mathrm{ppp}$ |
| Turnovers | $-\mathrm{ppp}\,\mathrm{TOV}$ |

There are no play-by-play, impact or role terms. Percentiles rank every skill and part among all prospects since 2007, and within the height group, after a 300-minute pull toward the average.

**Matching to NBA careers.** A prospect is linked to an NBA player by draft year and pick (`DRAFT_YEAR`, `DRAFT_NUMBER` in the season features), with name matching as the fallback. Name-only matching had missed 25 drafted players in the top 40 picks (Yi Jianlian, Herb Jones, Nic Claxton, Moe Wagner and others), whose careers counted as zero.

**Projection (career target, rebuilt 2026-12-21).** The target is NBA career value: $\sum_{\text{all seasons}} \max(0, \mathrm{PVA}_{36} - f)\cdot \mathrm{MIN}/36$, with $f$ the 5th percentile of NBA seasons of 250+ minutes ($\approx -2.05$). Prospects who never played score 0. The target is ranked within each class, so the 2023 class (three-plus seasons) is compared only with itself. Training uses drafted prospects from 2007–23, the classes with at least four NBA seasons begun (latest season start − 3). Draft position is never an input.

The score is the equal-weight average of three models (added SVR 2026-12-21):
- **Ridge** (standardized, $\alpha$ by CV) on 15 inputs: the nine ledger parts plus turnovers; age, height, weight, minutes a game and games; college versus pro.
- **Gradient boosting** (`HistGradientBoostingRegressor`, 400 trees, learning rate 0.02, 6 leaves, 30 per leaf, L2 2.0) on those inputs plus shooting (free-throw and three-point percentage shrunk toward 72% / 33% with 30 / 40 attempt priors, three-point and free-throw rates), raw per-36 rates (points, threes, assists, rebounds, steals, blocks, fouls, turnovers), age squared, age × ledger total, BMI and season minutes.
- **Support vector regression** (RBF kernel, $C = 0.1$, $\epsilon = 0.1$, standardized) on the ridge inputs, adding gentle nonlinearity in age and minutes.

Rows whose per-game minutes imply more than 45 points per 36 are data errors (Jay Scrubb, 2020, 2.2 minutes a game) and get the class median minutes.

**Roster talent (added 2026-12-21).** `drafted_teammates` counts other prospects from the same college in the same class (past classes: drafted players; the current class: board prospects scaled by 60 ÷ class size), plus `minutes_x_teammates`. Both enter all three models as the "Teammates in the class" driver. Role-limited players on stacked rosters were under-rated (Booker at Kentucky 2015: 21.5 minutes a game behind four other draftees). Out of sample before the correction stage: within-class 0.477 → 0.486 (better in 10 of 17 classes), projected top-5 busts 37 → 29, Booker 35th → 47th, Brunson 25th → 46th. Not adopted: age × pro play, minutes × pro play and per-36 × pro play (0.478, 8 of 17 classes better); FT% × three-point rate in the linear models (0.472); a bench-minutes × teammates term alone (0.476–0.478). The trade-off is that starters on stacked rosters also rise: Bagley 88th → 95th and Josh Jackson 92nd → 96th after the correction.

**Top-end correction (added 2026-12-21, against busts).** Out of sample, the blend over-rated top prospects whose production came from offensive rebounds, interior efficiency, a heavy build and fouls (Okafor, Bagley, Derrick Williams, Portis), and under-credited skill signals (FT%, three-point rate, assists, turnovers as a creation proxy). A second ridge ($\alpha = 30$, standardized) is fitted on the blend's *out-of-class* residuals for training rows whose blend score is in the top 20%, using FT%, 3P%, 3PA rate, true shooting, assists, turnovers, offensive rebounds, fouls and steals per 36 and BMI (widened later the same day to also read age, blocks, defensive rebounds, points, minutes, teammates and height). Its prediction is added only to rows whose blend score clears that same top-20% threshold, and its contributions join the drivers. Each fold builds its residuals with its own inner leave-one-class-out, so past-class projections stay fully out of sample. Nested validation (2007–23): projected top 5 per class scoring below their class's 70th career percentile fell from 37 to 26 of 85, and the top-5 mean career percentile rose from 72.4 to 77.9 (better in 12 classes, worse in 4), with within-class correlation 0.477 → 0.480. Not adopted: raising the career-value floor to the 25th or 50th percentile (busts barely moved, within-class fell to 0.464–0.473), size × steals/blocks, size × assists and size × FT interactions (0.484 within-class but no bust change), and top-weighted sample weights (within-class fell to 0.461–0.469).

**Rotation chance** is a logistic model on the ridge inputs for $\ge 4{,}000$ NBA minutes in the first four seasons. The displayed percentile ranks the score against the training prospects' out-of-sample scores. Past classes are always projected with their own class left out. **Drivers** average, with the same weights, each input group's ridge contribution $100\,\beta_k (x_k-\mu_k)/\sigma_k$ and its boosted and SVR occlusion effects (the change in prediction when the group's inputs are set to the training median), in percentile points.

Leave-one-class-out validation against career value (labels from the slot matching above):

| Model (classes 2007–22, n = 947) | Rank corr. with career value | Within-class corr. | Projected top 10 with 4,000+ minutes in 4 seasons | Rotation AUC |
|---|---|---|---|---|
| Draft position (reference, not used) | 0.64 | — | — | — |
| Previous ridge on early value (first 4 seasons) | 0.449 | 0.454 | 68.8% | 0.721 |
| Ridge + boosting on career value | 0.469 | 0.472 | 68.8% | 0.721 |

On all training classes 2007–23 (n = 1,005) ridge + boosting scored 0.468 (within class 0.470), top 10 68.2%, AUC 0.717. The three-model blend scored 0.474 (within class 0.480), top 10 67.1%, AUC 0.724. With the top-end correction it scored 0.475 (within class 0.486), top 10 70.0%, top-5 mean career percentile 76.3, AUC 0.724. With roster talent added it scored 0.482 (within class 0.487), top 10 71.2%, top-5 mean career percentile 77.5. **With the correction widened to also read age, blocks, defensive rebounds, points, minutes, teammates and height, the shipped model scores 0.484 (within class 0.491), top 10 72.9%, top-5 mean career percentile 77.6, AUC 0.734.** Gem and bust benchmark (nested, 2007–23): projected top-5 busts 28 of 85, projected top-10 below the class median 26 of 170, 63% of eventual top-10% careers projected in the class top 25%, and 37% of those picked 15th or later. Tested for gems and not adopted: a star-probability classifier blended in (one more late star of 38, one more bust), upside (80th-percentile) and downside (20th-percentile) quantile models, and band corrections for the 40–80% and 50–80% ranges (late stars found fell to 29%)., against 0.64 for draft position. Model sweep (within class, ridge alone 0.457): elastic net 0.419, Bayesian ridge 0.467, spline additive 0.462, kernel ridge 0.470, SVR 0.470–0.477, small MLP 0.466, random forest 0.435, extra trees 0.428, boosting with 16 leaves 0.411 — more flexible models overfit about 1,000 players. Competition tiers (power conference, mid-major, low-major, junior college, Europe senior and development, NBL/CBA, G League) built from school and club were tested and not used: 0.476 as indicators, 0.482 as one level scale, against 0.480 without. Tested and not adopted (within-class rank correlation with career value, ridge on career value = 0.457): shooting features in the ridge (0.449), raw rates (0.450), age and size interactions (0.441), class year and share of games started (0.437), a smoothed school effect (0.450), nationality (0.451), weighting classes by career maturity (0.456), a target averaging early and career value (0.457), boosting alone (0.40–0.44). Every pre-draft season was also fetched from RealGM (1,290 profiles, 2026-12-21; fetcher and cache since removed) and tested: number of seasons, prior minutes, career-long FT% and 3P%, minutes-weighted career production, previous-season production and year-over-year change in each skill. Added to the boosted model they moved within-class correlation by +0.006 (better in 11 of 17 classes), which is noise, so they are not used. The remaining gap to draft position is scouting the box score can't see.

### 3.0b Prospect-to-NBA comparisons

Built in `pipelines/prospects_pipeline.py::compute_similarity_matrix` (scoring) and `_build_similarity_payload` (display selection). The scoring path is shared verbatim with the offline tuner (`scratch/tune_points.py`), so the evaluated space and the production space are identical by construction.

### 3.1 Design constraints

- **Pre-draft information only** on the prospect side: per-36 box statistics, shooting rates, minutes, listed height/weight. No draft position, no post-draft data.
- **Height/weight budget cap**: the combined squared weight of the two size dimensions may not exceed 25 percent of the total squared weight,
  $$w_h^2 + w_m^2 \le 0.25 \left( w_h^2 + w_m^2 + \textstyle\sum_f w_f^2 \right),$$
  preventing the optimizer from collapsing to a trivial size-identity match.

### 3.2 Peer-relative feature space (versioned foundation)

The central normalization idea: a prospect and an NBA player are compared by *where each stands among their own peers*, the unit that transfers across the college-to-NBA gap. **How** that standing is encoded is a versioned choice (the `feature_norm` field, §3.8). Three foundations are implemented; both sides of the comparison always use the same encoding.

Thirteen features are used (ten base, two engineered playstyle, one caliber, computed identically on both pools):

```
pts_per36, reb_per36, ast_per36, blk_per36, stl_per36,
fg3a_rate, fta_rate, ts_pct, ast_pct, mpg,
stocks        = stl_per36 + blk_per36,
scoring_load  = pts_per36 * (1 - clip(ast_pct, 0, 1)),
quality       = projection percentile (prospect) / career generated-points percentile (NBA)
```

The **quality** axis is the absolute-caliber rank. Since 2026-12-21 a prospect's quality is their projection percentile (§3.0; out of sample for past classes) and an NBA player's is their career generated-points percentile (§5.1); both are ranked across the whole pool, not within a height bucket. It replaced the legacy polygon APFV of §1.4. On the points metric (§3.5) the swap scores 1,063 vs 1,066 for the polygon and raises counterpart-in-top-7 from 264 to 271 of 500, with no other retuning. It is the unit that prevents an elite, balanced prospect from collapsing onto generic same-shape journeymen.

The NBA pool is players with $\ge 200$ career games; the prospect pool is the prospect's own draft class (the full board of roughly 60 players). For each feature $f$ with raw value $v$:

- **`percentile`** — empirical rank within the pool, $p = \#\{j : v_j \le v\} / |\text{pool}|$ (NBA side uses precomputed `*_global_pctile/100` where available). Robust to skew and small samples; output in $[0,1]$.
- **`zscore`** — parametric standardization within the pool, $z = (v - \mu_{\text{pool}}) / \sigma_{\text{pool}}$, using the pool mean and standard deviation. Output centered at 0 with unit spread.
- **`hybrid`** *(active, `v4_hybrid`)* — the feature vector is the **concatenation** of the percentile block and the z-score block, the latter scaled by a fixed $\zeta = 0.25$ (`HYBRID_Z_SCALE`) so the two blocks sit on a comparable spread under one shared bandwidth:
  $$x = \big[\, p_1,\dots,p_d,\; \zeta z_1,\dots,\zeta z_d \,\big] \in \mathbb{R}^{2d}.$$
  The $2d$ per-feature weights (§3.3) let the tuner decide how much each representation of each feature contributes; zeroing the z-block recovers the pure percentile engine exactly, so the hybrid subsumes it and was tuned upward from that anchor.

Height and weight are standardized against the pooled prospect-plus-NBA distribution under every foundation (they transfer in absolute terms, so they are never rank- or pool-relative):

$$\tilde h = \frac{h - \mu_h}{\sigma_h}, \qquad \tilde m = \frac{m - \mu_m}{\sigma_m}.$$

### 3.3 Weighted distance and base score

Let $x_p, x_j$ be the feature vectors of the chosen foundation (§3.2), augmented with the two standardized size dimensions, and $w$ the tuned weight vector (one weight per feature dimension, then height, weight — so length $d+2$ for `percentile`/`zscore`, $2d+2$ for `hybrid`). The base similarity is a kernel on weighted Euclidean distance:

$$d(p, j) = \lVert w \odot (x_p - x_j) \rVert_2, \qquad
s_0(p, j) = \begin{cases}
\exp\!\left(-\dfrac{d^2}{2\beta^2}\right) & \text{kernel} = \texttt{gaussian} \\[2mm]
\exp\!\left(-\dfrac{d}{\beta}\right) & \text{kernel} = \texttt{laplacian.}
\end{cases}$$

The kernel is a versioned field (§3.8). The **active `v4_hybrid`** foundation uses the Gaussian kernel with $\beta = 0.055$ and the $2d + 2 = 28$ tuned weights (percentile block, then z-score block, then height, weight):

$$\begin{aligned}
w_{\text{pct}} &= (0.0,\, 0.26,\, 0.0,\, 0.417,\, 0.184,\, 0.178,\, 0.197,\, 0.1,\, 0.347,\, 0.051,\, 0.077,\, 0.062,\, 0.122) \\
w_{\text{z}}   &= (0.1,\, 0.0,\, 0.0,\, 0.15,\, 0.1,\, 0.0,\, 0.1,\, 0.0,\, 0.0,\, 0.05,\, 0.0,\, 0.0,\, 0.0) \\
w_{\text{hw}}  &= (0.290,\, 0.319).
\end{aligned}$$

The z-block adds rim-protection, scoring, stocks, free-throw-pressure and minutes signal on top of the percentile core. The height/weight weights satisfy the budget cap (§3.1) at ratio $0.249 \le 0.25$ of the total squared weight.

### 3.4 Graph smoothing (second-order similarity)

Let $N_7(j)$ be the first seven entries of NBA player $j$'s `similar_players` list (Section 2). The final score blends each candidate's own similarity with the best similarity in its NBA-NBA neighborhood:

$$s(p, j) = (1 - \lambda)\, s_0(p, j) + \lambda \max_{k \in N_7(j)} s_0(p, k), \qquad \lambda = 0.35 \;\text{(active)}.$$

Candidates whose *neighborhoods* resemble the prospect rank higher, so the player the prospect actually becomes tends to sit at most one hop from the displayed comps. This uses NBA-side information only.

### 3.5 Tuning objective

The full foundation — `feature_norm`, `kernel`, the feature set, weights, bandwidth, and smoothing $\lambda$ — maximizes a **points** metric over the 2007–2023 draft classes ($n = 490$ prospects with an NBA counterpart in the pool), evaluated on the raw engine output *before* exact-name filtering and through the literal production scoring path (`tune_points.py` calls `compute_similarity_matrix`). Per prospect (max 9):

- **+2** if the prospect's NBA counterpart (same player, matched by normalized name) ranks in the top 7 of $s(p, \cdot)$;
- **+1** for each NBA player in that top 7 whose own top-7 NBA-NBA similars contain the counterpart (the second-order, neighborhood term that §3.4 smoothing optimizes).

The tuner maximizes total points, breaking ties by counterpart top-7 recall and then by mean counterpart rank. Optimization is random search followed by coordinate descent; the height/weight budget (§3.1, cap $0.25$) is enforced at every step, and classes 2024+ are excluded (insufficient NBA sample). For the `hybrid` foundation the weight vector has $2d$ feature dimensions and the search is seeded from the percentile solution (z-block at zero), so it provably starts at the percentile engine's score and climbs from there.

**Foundation comparison** (production code path, identical eval):

| Foundation (`feature_norm`, kernel) | Points | Counterpart top-7 | Median rank |
|---|---|---|---|
| `percentile`, laplacian (`v3_tau067`) | 1164 (26.4%) | 56.3% | 6 |
| `zscore`, gaussian (best, not shipped) | 541 (12.3%) | 26.9% | 38 |
| **`hybrid`, gaussian (`v4_hybrid`, active)** | **1208 (27.4%)** | **57.8%** | **4** |

A pure z-score foundation roughly halves counterpart recall: standardization is sensitive to the skewed, small-sample distributions of college box scores, where empirical rank is robust. The hybrid keeps the percentile core and adds a z-score block, which strictly improves all three metrics over the percentile engine. Re-running the tuner with `--norm` reproduces each row.

**Check after the NBA similarity rebuild (2026-12-21).** §3.4 smoothing and the one-hop points both read NBA top-7 lists, so the shipped foundation was re-scored on the old and new `player_profiles.json` with the same evaluation code (500 prospects, 2007–2023 classes). That code was the compiled copy of `tune_points.py`, because the source file on disk is partly blank. Its baseline differs from the table above (835 vs 1208), so compare rows within this table only.

| $\lambda$ | Old lists: points, top 7, one-hop, median rank | New lists: points, top 7, one-hop, median rank |
|---|---|---|
| 0.25 | 828, 278, 272, 5 | 1025, 281, 463, 5 |
| **0.35 (shipped)** | **835, 265, 305, 6** | **1066, 264, 538, 5** |
| 0.45 | 804, 244, 316, 8 | 1071, 248, 575, 8 |

Direct hits are unchanged and one-hop points rise by 76%: the prospect's real counterpart now shows up far more often among its comps' own comps. $\lambda = 0.35$ stays. 0.45 scores 5 more points but loses 16 direct hits and pushes the median rank from 5 to 8. Stored prospect comps change only when they are regenerated.

### 3.6 Display selection

Exactly four comps are stored per prospect. The displayed *score* is the raw composite $s(p, j)$; the display *ranking* applies multiplicative, selection-stage-only adjustments (they never touch the similarity matrix or the tuning metric):

$$R(p, j) = s(p, j) \cdot \underbrace{\left(1 - \bar{s}_j\right)}_{\text{popularity penalty}} \cdot \underbrace{\left(0.35 + 0.65\, E_j\right)}_{\text{establishment prior}} \cdot \underbrace{\exp\!\left(-\frac{\max(0,\, \sigma_p - \sigma_j)}{\tau}\right)}_{\text{scoring-volume affinity}}$$

where

- $\bar{s}_j = \frac{1}{n_p}\sum_p s(p, j)$ is candidate $j$'s mean similarity across every prospect in the run. Subtracting it multiplicatively demotes "universal attractor" players who score well against everyone; because the factor is bounded in $(0, 1]$, a dissimilar player can never outrank a similar one.
- $E_j = \frac{1}{2}\left(\mathrm{pctile}(\text{career minutes}_j) + \mathrm{pctile}(\mathrm{APFV}_j)\right)$ is a career-establishment percentile. Among similarly shaped candidates this prefers the player with the more substantial career, correcting systematic pessimism without using draft position or any prospect-side post-draft data.
- $\sigma_p, \sigma_j$ are points-per-game percentiles (prospect within its board, NBA within the comp pool). The factor is **one-sided** ($\tau = 0.20$): it fires only when a prospect outscores a candidate, demoting same-shape role-player comps for high-volume scorers (Edwards, Dybantsa) while leaving a low-volume prospect's high-scoring comps untouched, so playmakers and defenders keep their star comps. Because the box-score/efficiency features carry near-zero tuned weight (§3.3 — scoring volume does not transfer across the college→NBA gap and hurts counterpart recall), this is the layer that restores scoring face-validity without disturbing the tuned metric. Setting $\tau = 0$ disables it. The full parameter set is versioned (§3.8).

Selection then walks the ranking $R(p, \cdot)$ in descending order over the top $4 \times 10 = 40$ candidates subject to:

1. **Counterpart exclusion**: any NBA player whose normalized (diacritic- and punctuation-insensitive) name equals the prospect's is masked out, so the prospect's own NBA counterpart never appears.
2. **Era diversity**: at most 2 comps per career-era bucket (late-90s, early-2000s, late-2000s, early-2010s, late-2010s, 2020s, by career midpoint).
3. **Usage cap**: no NBA player may appear more than 2 times across all prospects in a single run (one draft class, or one current board). Earlier-processed prospects claim first; later ones fall to the next-best distinct comp. The era constraint is relaxed before the usage cap if a prospect runs short.

The four selected comps are stored and returned in decreasing order of a similarity-weighted career production index,

$$I_j = \left(1.0\,\mathrm{PPG}_j + 1.9\,\mathrm{APG}_j + 0.75\,\mathrm{RPG}_j\right) \cdot \frac{\text{display}_j}{100},$$

where each per-game rate is derived from career rates as $\mathrm{XPG}_j = \text{x\_per36}_j \cdot \text{mpg}_j / 36$ and $\text{display}_j$ is the displayed similarity percentage (Section 3.7).

### 3.7 Displayed percentage

Composites are well below 1.0 on the kernel scale, so the shared cosine-calibrated transform does not apply. Prospect comps use a concave map with the versioned exponent $\gamma$ (`similarity_gamma`, default $0.2$):

$$\text{display} = 100 \cdot \left[\mathrm{clip}(s,\, 0,\, 1)\right]^{\gamma}.$$

This is a cosmetic transform applied after ranking and selection; it never affects which comps are chosen. The displayed range recalibrates with the foundation — under the active `v4_hybrid` engine stored comps span roughly the high-30s to high-70s, widening as the Gaussian kernel separates strong from weak matches more sharply than the prior Laplacian.

### 3.8 Versioned foundation and tuning

A version is a named JSON parameter set under `app/data/tuning/versions/`, with `active.json` naming the live one. Crucially, a version captures the **algorithmic foundation**, not just coefficients:

- `feature_norm` — `percentile`, `zscore`, or `hybrid` (§3.2);
- `kernel` — `laplacian` or `gaussian` (§3.3);
- `features`, `weights`, `bandwidth`, `smooth_lambda`, `smooth_topk` (§3.3–3.4);
- the display-selection knobs of §3.6 — `similarity_gamma`, `popularity_penalty`, `max_appearances`, `establishment_floor`, `establishment_alpha`, `quality_bucket`, and the scoring-affinity `scoring_affinity_tau`.

Because the foundation fields are versioned, switching from the percentile engine to the hybrid engine — a change in the distance metric itself — is the same pointer flip as any weight tweak, not a code edit. `prospects_pipeline` overlays the active version on the code-default constants at import (`apply_tuning`/`current_tuning`); the constants are the fallback when no store is present, and `prospect_tuning.LEGACY_PARAM_DEFAULTS` supplies `feature_norm=percentile`/`kernel=laplacian` for version files written before the foundation fields existed, so older versions keep their original behavior.

Manage versions with `app/scripts/prospect_tuning_cli.py` (`list`, `show`, `diff`, `activate`, `snapshot --set key=value`, `regenerate [--version NAME]`). `regenerate` recomputes comps from the stored prospect datasets without re-scraping and rewrites the outputs, so two foundations can be compared on the same board. The tuner `scratch/tune_points.py --search --norm {percentile|zscore|hybrid} [--kernel ...]` re-derives a foundation's optimum.

Shipped lineage (all percentile/laplacian except where noted): `v1_baseline` ($\tau = 0$) → `v2_scoring_affinity` ($\tau = 0.20$) → `v3_tau067` ($\tau = 0.067$) → **`v4_hybrid`** (active; `feature_norm=hybrid`, `kernel=gaussian`, the first foundation change — see §3.5 for the gain over `v3`). Reverting to any percentile engine is `activate v3_tau067 && regenerate`.

---

## 4. Lineup synergy

Computed in `analytics/lineup_synergy.py::calculate_lineup_synergy` for an arbitrary set of five player-season rows. The output is a synergy score in $[0, 100]$, a six-axis style vector of percentiles, a factor breakdown, narrative strengths/weaknesses, and a list of similar historical starting lineups.

### 4.1 Role assignment

Each player receives up to two roles from league-relative z-scores of their season rates (thresholds applied in order; first creation role, then shot-mix role, then interior/defense):

| Role | Condition (z-scores) |
|---|---|
| Playmaker | $z_{\text{ast}} > 0.8$ and $z_{\text{ast\%}} > 0.6$ |
| Designated Scorer | else $z_{\text{pts}} > 0.8$ and $z_{\text{ast\%}} < 0.4$ |
| Secondary Creator | else $z_{\text{ast}} > 0.2$ and $z_{\text{pts}} > 0$ |
| Perimeter Specialist | $z_{\text{3pa rate}} > 0.6$ |
| Rim Attacker | else $z_{\text{fta rate}} > 0.5$ and $z_{\text{pts}} > 0$ |
| Interior Presence | ($z_{\text{reb}} > 0.7$ or $z_{\text{blk}} > 0.7$) and $z_{\text{3pa rate}} < -0.4$ |
| Defensive Specialist | ($z_{\text{stl}} > 0.8$ or $z_{\text{blk}} > 0.8$) and not Interior Presence |

A fallback assigns Secondary Creator / Interior Presence / Defensive Specialist by sign of $z_{\text{pts}}$, $z_{\text{reb}}$.

### 4.2 Collective lineup statistics

Per-36 rates are summed over the five players and scaled by $48/36 = 1.3\overline{3}$ to project a full team-game stat line: three-point attempts, paint attempts, assists, made field goals, rebounds, blocks. Derived quantities:

$$\text{ast\%}_{\text{proj}} = 100\,\frac{\mathrm{AST}_{\text{proj}}}{\mathrm{FGM}_{\text{proj}}}, \qquad
\text{paint\_score} = \mathrm{REB}_{\text{proj}} + 4\,\mathrm{BLK}_{\text{proj}}.$$

Paint attempts per player are estimated from non-three attempts with an archetype-dependent ratio:

$$\text{paint FGA} = (\mathrm{FGA} - \mathrm{3PA}) \cdot
\begin{cases}
0.80 & z_{\text{reb}} > 0.5 \text{ or } z_{\text{blk}} > 0.5 \\
0.30 & \mathrm{3PA}/\mathrm{FGA} > 0.45 \\
0.45 & \text{otherwise.}
\end{cases}$$

A per-player defense score (summed over the lineup) is

$$D = \text{stl}_{36} + 1.2\,\text{blk}_{36} +
\begin{cases} 1.5 & \text{primary role Defensive Specialist} \\ 1.0 & \text{primary role Interior Presence} \\ 0 & \text{otherwise.} \end{cases}$$

The same statistics are computed for every actual starting lineup of the chosen season; their means ($\overline{\mathrm{REB}}$, $\overline{D}$, $\overline{\text{paint}}$, $\overline{\mathrm{BLK}}$) serve as league baselines.

### 4.3 Style vector

Six season-relative percentiles are first calculated against the season's real starting lineups:

- **Pace**: minutes-weighted average of each player's team pace.
- **Three-point shooting**: lineup spacing measured by *ability* rather than volume. Each player's three-point gravity is a credibility-shrunk 3PT%, $\;g_i = (\mathrm{3PM}_i + k\,\ell)/(\mathrm{3PA}_i + k)$ with prior strength $k = 40$ and league mean $\ell = 0.355$; players below a minimum attempt rate ($\mathrm{3PA}_{36} < 1.5$) are treated as non-shooters and floored to $g = 0.30$ so a low-volume hot streak is not mistaken for floor spacing. The lineup spacing value is $\overline{g}$ across the five players, ranked against comparable starting units.
- **Paint**: projected paint attempts from the five player profiles.
- **Rebounding**: projected total rebounds from the five player profiles.
- **Defense**: the summed box-score defense signal $D$. This is a limited proxy for defensive playmaking and rim protection, not a direct estimate of scheme or point-of-attack defense.
- **Playmaking**: $0.55 \cdot \mathrm{pctile}(\mathrm{AST}_{\text{proj}} \mid \text{starting lineups}) + 0.45 \cdot \mathrm{pctile}(\text{ast\%}_{\text{proj}} \mid \text{starting lineups})$.

The displayed fingerprint then blends the lineup-only percentiles with the selected-season style percentiles of the players' actual teams: 40% lineup / 60% team context for pace, paint, and rebounding; 30% / 70% for defense; and 60% / 40% for playmaking. Three-point shooting remains entirely lineup-derived. The predictive model uses the lineup-only percentiles so team identity does not leak directly into a custom lineup's outcome projection.

### 4.4 Synergy score

The scorer is trained on every stored historical team and its starting lineup. The target is regular-season win percentage. Successful teams ($w \ge 0.55$) and unsuccessful teams ($w \le 0.45$) receive twice the sample weight of the middle band so the model learns the difference between lineups that materially win and lose rather than collapsing toward .500.

The model has two views of a lineup:

- **Quality** uses additive player evidence: lineup mean, top-two, and floor talent; scoring; efficiency; playmaking; rebounding; defense; and availability.
- **Fit** uses complementarity evidence: shooting coverage and spacing floor, primary and secondary creation, secondary scoring, perimeter defense, rim protection, rebounding support, two-way coverage, role coverage and entropy, role concentration, skill redundancy/diversity, positional balance, season-relative lineup style, and the creation-spacing, inside-out, and defense-rebounding interactions.

Both views use season-relative percentiles, so a 1990s lineup and a 2020s lineup are evaluated against the environments in which their players performed.

Two ridge layers are cross-validated with season-held-out folds. The quality layer first estimates the result justified by additive player value. Inner season-held-out predictions produce honest training residuals, and the fit layer learns only the portion of team results left unexplained by quality. This keeps fit from claiming credit for correlated star talent.

`quality_score` is the quality prediction's percentile among the 892 training lineups. `fit_score` is the residual fit prediction's percentile. `projected_win_pct` is quality plus the residual fit effect, clipped to $[.10,.90]$. `synergy_score` is the combined prediction's percentile among the model's fitted historical starting units. The response also returns an empirical 80% projection range using the 10th and 90th percentiles of the fully held-out residuals.

The final outcome blends the additive quality-plus-fit estimate with a gradient-boosted model over the same lineup features. The blend weight is selected using season-grouped cross-validation so records from the evaluated season never train its fold. Lineup identity, team identity, and stored team records are not available to the scorer.

The five breakdown channels are the signed standardized fit-feature contributions from the residual model, expressed in winning-percentage points:

$$\Delta_g = 100 \sum_{j \in g} \beta_j z_j,\qquad
g \in \{\text{playmaking, spacing, interior, defense, overlap}\}.$$

Strength/weakness narratives use the same season-relative style dimensions and learned contribution channels. Because the target is team regular-season performance and the inputs describe full-season player profiles, the result is a team-level projection for a hypothetical starting unit, not a possession-weighted five-man on/off rating.

Weakness volume is severity-aware. Lineups below the 34th outcome percentile surface four distinct flaws, the 34th–46th percentile surfaces up to three with a minimum of three when non-conflicting evidence is available, and the 46th–58th percentile surfaces two. Missing slots are filled from the weakest remaining season-relative dimensions and labeled as secondary concerns when they are not absolute liabilities. Fit-channel weakness gates are calibrated to roughly the bottom decile of each channel, and role redundancy is exposed as its own shared Lineup Synergy and Lineup IQ trait. A trait cannot be returned as both a strength and a weakness.

Lineup IQ uses this same outcome model for both the challenge and every possible one-player replacement. Its roster-move grade is based on projected wins rather than percentile movement:

$$S_{\text{move}} = 50 \cdot \operatorname{clip}\left(\frac{\Delta W_{\text{selected}}}{\max(\Delta W_{\text{available}})}, 0, 1\right).$$

The final Manager IQ score adds the 50-point lineup-read grade to the 50-point roster-move grade. Lineup index, player quality, and fit explain why the outlook changed but do not create separate scoring systems.

### 4.4b Talent from possession value (added 2026-12-21)

The lineup model's quality block gains `value_mean`, `value_top_two` and `value_floor`: the five starters' season PVA percentiles (§5), falling back to the box-score talent composite for prospects. Retrained on the same 892 starting units with the same cross-validation:

| Model | RMSE (win%) | MAE (win%) | Quality-only RMSE | Tail AUC |
|---|---|---|---|---|
| Box-score talent only (retrained on today's data) | 0.1065 | 0.0852 | 0.1093 | 0.910 |
| **+ PVA talent** | **0.1015** | **0.0809** | 0.1032 | **0.926** |

Mean error falls from about 7.0 to 6.6 wins. The player rows are enriched with `pva_percentile` at startup (`with_value_percentile`), and `scripts/build_lineup_synergy_scores.py` regenerates the stored scores locally. Train with the server's Python: scikit-learn 1.9 in `app/.venv` breaks the tree export in `_fit_gradient_boosting`.

**Lineup IQ.** `/game/evaluate-swap` outlooks now carry `talent_wins` (projected − fit − 41) and `fit_breakdown_wins`, and the response adds `best_move`: the highest-projecting swap from the same roster, found by the search that already scores the roster move.

### 4.5 Similar historical lineups

Every historical starting lineup $(T, s)$ is scored against the custom unit as a blend of four affinities.

**Style affinity.** With both style vectors scaled to $[0,1]^6$ and axis weights $u = (0.75, 1.20, 1.00, 1.15, 1.20, 0.95)$ for (pace, three-point shooting, paint, defense, playmaking, rebounding):

$$d = \sqrt{\frac{\sum_k u_k (a_k - b_k)^2}{\sum_k u_k}}, \qquad
A_{\text{style}} = \max\!\left(0,\; 1 - \frac{d}{0.78}\right).$$

**Role affinity.** Cosine similarity between the two seven-dimensional role-count vectors (each player contributes up to two roles).

**Quality affinity.** The outcome model supplies the target winning percentage directly:

$$A_{\text{qual}} = \max\!\left(0,\; 1 - \frac{|w_{\text{hist}} - w^*_{\text{model}}|}{0.52}\right).$$

**Player affinity.** Exact roster matches are removed first; the remaining players are matched by maximum-weight bipartite assignment (permutation search) where a pair's weight is the NBA-to-NBA `similar_players` display score divided by 100 (checked in both directions), else $0.35$ for same role, else $0.15$:

$$A_{\text{player}} = \frac{\#\text{exact} + \max_{\sigma} \sum_i \mathrm{sim}(p_i, h_{\sigma(i)})}{5}.$$

**Combination.** With exact-overlap count $e$:

$$w_p = \min\!\left(0.55,\; 0.12 + 0.10\,e + 0.22\max(0,\, A_{\text{player}} - 0.35)\right),$$

$$S_{\text{base}} = w_p A_{\text{player}} + (1 - w_p)\left(0.54\,A_{\text{style}} + 0.26\,A_{\text{role}} + 0.20\,A_{\text{qual}}\right).$$

For near-exact rosters ($A_{\text{player}} \ge 0.6$) a quadratic boost pulls the combined score toward $A_{\text{player}}$:

$$t = \left(\frac{A_{\text{player}} - 0.6}{0.4}\right)^2, \qquad
S = S_{\text{base}} + t\,(A_{\text{player}} - S_{\text{base}}),$$

and lineups sharing $e \ge 2$ actual players receive an additive bonus of $0.045\,(e - 1)$, capped at $1.0$. The displayed percentage is $100\,S$.

**Selection.** The final list of eight is chosen by a staged heuristic: first lineups with $e \ge 4$ and score $\ge 78$, then $e \ge 3$ and score $\ge 64$ (roster continuity), then the best candidate $\ge 58$ from each decade not yet represented, then greedy fill maximizing score minus diversity penalties ($-5$ per already-selected lineup from the same franchise, $-3$ per same decade, $-4$ if it shares four starters with an already-selected lineup, $+6$ if $e \ge 3$). The result is sorted by score descending.

---

## 5. Possession Value Added (PVA)

Built in `analytics/player_profiles/winning_value.py`, served on `GET /players/{id}` (career) and `GET /players/{id}?season=` as `possession_value`, `value_map` and `impact_timeline`; `GET /players/value-leaders` and the `value`/`value_total` columns of `GET /players/leaders` read the same index. Computed lazily from `player_season_features.parquet` plus `player_pbp_features.parquet` and cached in `app.state.winning_value_index`. PVA does not feed PFV/APFV or similarity; its season percentile is a talent input to the lineup model (§4).

### 5.1 PVA — the possession ledger

The design goal is the property OBP has in baseball and Corsi in hockey: a simple count whose team total *is* (approximately) the thing that wins. A basketball game is a sequence of possessions, so every box event is booked in points against the league-average value of a possession, $\lambda$ (league points per possession that season: $\sum\text{PTS} / \sum(\text{FGA} + 0.44\,\text{FTA} + \text{TOV} - \text{OREB})$, about 1.04–1.12):

$$\begin{aligned}
\text{scoring} &= \text{PTS} - \lambda_u\,(\text{FGA} + 0.44\,\text{FTA}), \qquad \lambda_u = \lambda - 0.012\,(u - \bar u)\\
\text{playmaking} &= 0.75\,\lambda\,\text{AST}\\
\text{ball security} &= -\lambda\,\text{TOV}\\
\text{rebounding} &= \lambda\,(0.5\,\text{OREB} + 0.25\,\text{DREB})\\
\text{defense} &= \lambda\,(\text{STL} + \text{BLK} - 0.5\,\text{PF})
\end{aligned}$$

$$\text{PVA}_{36} = \frac{36}{\text{MIN}}\sum \text{components} + \text{play-by-play terms (§5.1b)}.$$

A player who used every possession for an above-break-even score and ended every opponent possession would make their team's ledger strictly positive: maxed out, it is a guaranteed win, just as a lineup of 1.000-OBP hitters never makes an out. Credit scales with how much the player alone decided the possession: steals and blocks flip a possession outright (1), assists share the make with the shooter (¾), offensive rebounds are won about a quarter of the time by default (½), defensive rebounds about three quarters of the time (¼), and fouls hand over free throws (−½).

**Usage relief.** $u$ is possessions used per 36 ($\text{FGA} + 0.44\,\text{FTA} + \text{TOV}$) and $\bar u$ the season mean for rotation players (≥ 1000 minutes). Each extra possession used per 36 lowers the break-even efficiency by 0.012 points, the usage-efficiency trade-off: without it, low-usage rim-runners (efficient on few, easy shots) out-rank high-usage creators.

For a season still in progress the 1000-minute rotation bar scales with how far the season has gone: it is 1000 × min(1, season minutes leader / 2000). Completed seasons all have a leader above 2000 minutes, so they are unaffected; an in-progress season ranks players against its own regulars instead of against an empty pool.

**Role and sample adjustment (added 2026-12-21).** The raw ledger above is a per-minute rate, and before this adjustment it put bench specialists in the top 15. In 2025-26 that included Robert Williams III at 17 minutes a game, Paul Reed at 14, Joan Beringer at 8, and Ty Jerome after 339 minutes. The headline PVA is now an estimate that treats minutes as information: coaches see what the box score misses, and a short sample is noisy.

$$\begin{aligned}
d &= \text{PVA}_\text{raw} - 0.1\,\max(0,\ 32 - \text{MPG})\\
\hat d(\text{MPG}) &= a_s + b_s\,\text{MPG} \quad\text{(per season, least squares weighted by minutes; MPG capped at 40)}\\
\text{PVA} &= \frac{\text{MIN}\cdot d + 500\,\hat d(\text{MPG})}{\text{MIN} + 500}
\end{aligned}$$

The first line takes 0.1 points per 36 off for every minute a game below 32. Bench minutes come against bench units and in short, fresh stints. The other two lines shrink the result toward what players in the same minutes role produced that season, with a 500-minute prior. The difference, PVA − PVA_raw, is booked as a seventh component, `role`, so the components still sum to the headline. The payload adds `raw_per36` and `minutes_per_game`. Stars get a small negative `role` too (Jokić −2.2 in 2025-26), because even 2,000 minutes do not fully settle a per-36 rate. In-progress seasons shrink more, since nobody has many minutes yet.

All rows below use the lagged team test from the Validation paragraph, with each row's value replacing that test's own shrinkage unless the row says otherwise:

| Value used | Predicts next-season net rating, 1997-98 on (r) | 2014-15 on (r) |
|---|---|---|
| Raw ledger, unshrunk | 0.727 | 0.752 |
| Raw ledger, 600-minute shrink to replacement (the test as published) | 0.732 | 0.747 |
| Flat prior toward the rotation mean (500 minutes) | 0.716 | 0.729 |
| Role prior only (500 minutes) | 0.742 | 0.754 |
| **Role prior + bench discount (shipped)** | **0.740** | **0.752** |

The predictive gain is modest: about +0.01 r over the whole sample and none since 2014-15. A flat prior, the old display stabilization, does worse than either. The grid ranged over prior minutes 250–2500, a penalty of 0–0.5 per minute and a reference of 24–32 MPG, and the optimum is flat. On its own the role prior predicts 0.002 r better than the shipped version, but it still leaves 2025-26 bench bigs at 8th (Robert Williams III) and 14th (Mitchell Robinson). With the discount they rank 18th and 25th. So the discount costs about 0.002 r, which is noise, and it buys rankings that do not reward short stints.

Bench production is not fake on average: bench players promoted by 7 or more minutes a game kept, and even raised, their per-36 the next season (+1.1). The adjustment is not a claim that bench numbers collapse. It ranks players by the best estimate of their value given everything known, and how much the coach trusts them is part of that.

The lineup model (§4.4b) still reads the unadjusted ledger percentile (`pva_ledger_percentile`, the old flat 500-minute stabilization). It was trained and its scores cached on that input, and rotation-player percentiles move by about 8 points on average under the new value.

**Display percentile.** Per season, the role-adjusted PVA is ranked against rotation players. Career PVA is the minutes-weighted mean of season PVA, stabilized toward the pool mean with a 500-minute prior and ranked against players with ≥ 3000 career minutes.

**Leaderboard** (`GET /players/leaders`, `analytics/player_profiles/leaderboard.py`). The leaderboard is built from season box totals plus the precomputed value and advanced indexes. Players qualify at 300 minutes in a season (scaled by season progress, as for the rotation bar) or 1000 career minutes. Each row carries:

- GP, MPG and minutes
- adjusted and raw PVA with the role adjustment, and the season or career total
- the four skill components with their ranks
- the per-game box score: PTS, REB, AST, STL, BLK, TOV, FG%, 3P%, FT% and TS%
- every advanced-profile metric (value, display and percentile)
- up to three badges

`advanced_columns` lists the advanced metric specs for the client. Sort keys are `value`, `value_total`, `value_raw`, `gp`, `mpg`, `skill_*`, `box_*` and `adv_*`. Skill and advanced sorts use the stabilized percentile, so a 200-minute sample cannot top a column, and rows without the metric go last.

**Validation** (1996-97 to 2025-26, 892 team-seasons). For each team-season, each player's *previous*-season value (shrunk to the 20th-percentile replacement level with a 600-minute prior; rookies at replacement) is weighted by their current minutes, and the resulting roster score is correlated with the team's actual net rating:

| Metric | Predicts next-season net rating (r) | Same-season r | Year-to-year r |
|---|---|---|---|
| **PVA** | **0.729** | 0.803 | 0.83 |
| Game Score / 36 | 0.698 | 0.743 | 0.86 |
| APFV (§1.2) | 0.684 | 0.635 | 0.74 |
| Points / 36 | 0.584 | 0.511 | 0.87 |
| Minutes per game | 0.605 | 0.227 | 0.73 |

PVA beats Game Score on both halves of an even/odd-season split (0.713 / 0.744 vs 0.681 / 0.713). The ledger weights sit on a flat optimum: every combination of quarter-step weights near these predicts at 0.71–0.73, so the round values were chosen for interpretability. As with any box metric, off-ball and help defense are invisible.

**PBP head-to-head** (2008-09 to 2015-16, the window where every measure exists; 240 team-seasons, same lagged test):

| Measure | Predicts next-season net rating (r) | Year-to-year r |
|---|---|---|
| **PVA** | **0.740** | 0.84 |
| PIE (NBA.com) | 0.737 | 0.82 |
| On-court net rating | 0.687 | 0.53 |
| On/off net rating | 0.573 | 0.38 |
| PVA + 0.3 · on/off | 0.753 | 0.81 |

PVA ties PIE and beats both plus-minus measures, which are too noisy year to year to rank players on. Blending in on/off adds at most +0.013 r, costs reliability, and only exists from 2007-08, so PVA stays box-based.

### 5.1b Play-by-play terms (added 2026-12-21)

Where the data exists, five terms are added to the ledger. Each is centred on that season's rotation-player mean, so a player with no tracking data (anyone before 2013-14) is booked as average rather than penalized, and percentiles stay comparable across eras.

| Term | Component | Ledger value | Data from |
|---|---|---|---|
| Rim protection | defense | points saved at the rim: 2 × shots contested within 6 ft × (expected FG% − allowed FG%) | 2013-14 |
| Deflections | defense | ½ λ per deflection that was not a steal | 2016-17 (partial 2015-16) |
| Charges drawn | defense | 1 λ per charge (a forced turnover) | 2016-17 |
| Hockey assists | playmaking | ¼ λ per secondary assist | 2013-14 |
| On-court impact | impact (new component) | ¼ × 0.75 × on/off net rating per 100, shrunk with a 1500-minute prior | 2008-09 |

0.75 converts a per-100-possession margin to roughly per 36 minutes. On/off is too noisy to rank players on (year-to-year r 0.37 raw), but shrunk and at quarter weight it adds information the box score misses (help defense, spacing, screening) while the total still repeats at 0.81–0.83 year to year. Each term was tested one at a time, then jointly, on the lagged team test below. Rejected: loose balls (year-to-year r 0.18–0.29), box outs (overlaps rebounding, 0.55), contested shots and screen-assist points (no added prediction, t < 1.3), assist points created, potential assists, unassisted makes and pull-up shot-making (t < 1.9).

**Validation of the upgrade.** Same lagged test, but each team's roster score is centred within its season before correlating. Centring matters: PVA's league-wide level drifts with league efficiency while shares such as PIE do not, so an uncentred pooled test penalizes PVA for the era rather than for its ranking.

| Team seasons | Teams | PVA before | **PVA now** | PIE | Year-to-year r (before → now) |
|---|---|---|---|---|---|
| 1997-98 on | 863 | 0.708 | **0.720** | 0.707 | 0.83 → 0.81 |
| 2009-10 on (on/off era) | 510 | 0.715 | **0.740** | 0.705 | 0.84 → 0.82 |
| 2014-15 on (tracking era) | 360 | 0.704 | **0.737** | 0.693 | 0.85 → 0.82 |
| 2017-18 on (hustle era) | 270 | 0.686 | **0.721** | 0.683 | 0.85 → 0.83 |

The new and old versions correlate at 0.97 for rotation players since 2017-18, so rankings move at the margins: mostly rim protectors up and players with poor on/off down. A regression of team net rating on the six lagged components gives roughly equal coefficients (rebounding lowest, turnovers highest), and fitting them freely improves r by only 0.005–0.012, so the round ledger weights stay. The payload adds `details` (the five terms, in points per 36) and `tracked`.

### 5.2 Scoring by shot type and play type (replaces value sources)

Value sources, an inverse-Herfindahl count of how evenly the four gain components split (1 to 4), was retired on 2026-12-21: a "3.1 of 4" reads as arbitrary, and the shares it was built on ignored the negative components, so "scoring is 72%" was not 72% of the total. In its place the payload explains the scoring component itself.

**Shot type** (`possession_value.shots`, every season since 1996-97). Scoring is $\text{PTS} - b\,(\text{FGA} + 0.44\,\text{FTA})$ with the usage-adjusted break-even $b$ from §5. It splits exactly into four parts, each points made minus $b$ times the possessions spent:

| Key | Points | Possessions |
|---|---|---|
| `rim` | $2 \cdot$ restricted-area makes | restricted-area attempts |
| `midrange` | $2 \cdot$ other made twos | other two-point attempts (paint non-RA and mid-range) |
| `three` | $3 \cdot$ 3PM | 3PA |
| `free_throw` | FTM | $0.44\,$FTA |

Each row carries `points`, `made` and `attempts` per 36. Restricted-area makes and attempts come from `player_pbp_features.parquet` (`rim_fgm`, `rim_fga`); without them the twos are one `twos` row. Careers are minute-weighted averages of the season values.

**Play type** (`possession_value.play_types`, 2015-16 on). From Synergy play-type possessions and points per possession (`pt_poss_*`, `pt_ppp_*`): each type's `share` of the player's finished plays, plays `per36`, `ppp`, and `league_ppp`, the possession-weighted league average for that play type and season. Types under 4% of a player's plays are dropped, and at most six are listed. Careers sum possessions and points across seasons, with the league figure weighted by the player's own possessions.

**Skill ranks** (`possession_value.skill_ranks`). Scoring, playmaking, rebounding and defense are ranked separately, each as a percentile of its per-36 component within the season's rotation pool (careers: the ≥ 3000-minute pool), after stabilizing toward the pool mean with a 500-minute prior. The four skills share one unit, so none is weighted above another; the page headline names every skill in the top 25% ("Top 1% in playmaking and scoring, top 4% in rebounding") instead of a count out of four. Turnovers and on-court impact stay unranked rows.

**Skill parts** (`possession_value.breakdown`, added 2026-12-21). Each skill splits into parts that sum exactly to it, in the same per-36 unit:

| Skill | Part | Points per 36 | `rate` / `league` |
|---|---|---|---|
| Scoring | `volume` | $(\lambda - \lambda_u)(\text{FGA} + 0.44\,\text{FTA})$, the usage-relief allowance (negative for below-average usage) | possessions used per 36 / rotation mean |
| | `efficiency` | $\text{PTS} - \lambda(\text{FGA} + 0.44\,\text{FTA})$, points above a league-average possession on the same shots | true shooting / league true shooting |
| Playmaking | `assists` | $0.75\,\lambda\,\text{AST}$ | assists per 36 |
| | `hockey_assists` | the hockey-assist term (§5.1b; 0 before 2013-14) | secondary assists per 36 (null before tracking) |
| Rebounding | `offensive` | $0.5\,\lambda\,\text{OREB}$ | per 36 |
| | `defensive` | $0.25\,\lambda\,\text{DREB}$ | per 36 |
| Defense | `blocks` | $\lambda\,\text{BLK}$ + rim protection | blocks per 36 |
| | `steals` | $\lambda\,\text{STL}$ + deflections + charges | steals per 36 |
| | `fouls` | $-0.5\,\lambda\,\text{PF}$ | fouls per 36 |

Fouls are a third defensive part, so that the parts still add up to the defense number. Careers use the minute-weighted mean of season parts and rates; rates that are missing in a season (hockey assists before 2013-14) are skipped rather than counted as zero. The card shows the parts on one line under each skill label, with the per-36 rates in the hover text. The dot strip is half height on those rows, so the card stays the same size.

**Percentile views** (`possession_value.ranks`, `height_group`, `height_pool`). The card has a toggle between points, percentiles against the league and percentiles against the player's height group. Height groups are guards (6-3 and under), wings (6-4 to 6-8), bigs (6-9 to 6-11) and centers (7-0 and up). These are the `height_bucket` cut points, using the latest listed height from season data, then `player_profiles.json`. `ranks.league` and `ranks.height` each hold `total`, the six ranked components (the four skills, `ball_security`, `impact`) and every part as `skill.part`. The pools are the season's rotation players, or the ≥ 3000-minute career pool, restricted to the group for `height`. Components and parts are stabilized the same way as the skill ranks (500-minute prior toward the pool mean). `total` is the plain rank of the role-adjusted value, matching `percentile`. Role and sample size has no rank. A part with no measured rate (hockey assists before 2013-14) is left out. In the height view, value-map points carry `group`, so the dot strips show only that group.

**Display.** Shot types are drawn on a half court with each zone shaded by its points above average (orange above, red below); play types are listed most to least by share, sized by share, with a points-per-play chip against the league.

**Other payload changes.** `possession_value.total` is generated points over the season (per-36 × minutes ÷ 36; career: summed over seasons), shown as the hero's season or career total and as the `value_total` leaders column. `possession_value.label` names the two largest positive sources in points ("+7.4 from playmaking, +7.4 from scoring"). `value_map` lists up to 320 rotation players (or the ≥ 3000-minute career pool) with `value` (PVA per 36) and the four skill components `scoring`, `playmaking`, `rebounding`, `defense`, which draw the league dot strips. `impact_timeline` points carry `pva_total` instead of value sources.

**Prospects** (`scoring_by_shot` on `GET /draft/{id}`). College box scores have no shot zones, so prospects get `twos`, `three` and `free_throw` per 36 against $b$ = total points ÷ (FGA + 0.44 FTA) over every prospect since 2007 (about 1.17), each with a percentile in that pool.

**Shot zone heatmap (added 2026-12-21).** `possession_value.zones` carries the six NBA shot-location zones (restricted area, paint outside it, mid-range, left and right corner three, above-the-break three; 1996-97 on, from `shot_zones.parquet` via `pbp_features._zones`) plus free throws. Each zone has makes and attempts per 36, field goal percentage, the league percentage on the same attempts ($\sum \text{FGA}_s \cdot \text{lg\%}_s / \sum \text{FGA}_s$ over the player's seasons), the player's share of zone attempts and the league share over the same seasons. Free throws use FT% and FTA per FGA. The court colors each zone green when FG% is 2+ points above league, red when 2+ below, yellow otherwise; opacity is $\mathrm{clip}(0.1 + 0.3\cdot\text{share}/\text{league share}, 0.1, 0.75)$. Seasons without zone data fall back to the shot-type court.

## 6. Advanced profile (play-by-play era)

Built in `analytics/player_profiles/advanced_metrics.py` from `player_pbp_features.parquet` (`scripts/scrape_pbp_features.py` → `scripts/build_pbp_features.py`) and served as `advanced_profile`. Sources are stats.nba.com endpoints derived from play-by-play and tracking: LeagueDashPlayerStats (Scoring, Advanced) and shot zones since 1996-97, on/off from 2007-08, tracking (drives, passing, catch-and-shoot, pull-ups, touches, rim defense) from 2013-14, and hustle and Synergy play types from 2015-16.

Each candidate metric had to pass four tests before shipping: **explainable** (one sentence), **valuable** (says something about the player, not just volume), **reliable** (year-to-year r with ≥ 1000 minutes in both seasons, plus a fitted stabilization constant $k$ such that $r(m) = m/(m+k)$), and **advanced** (beyond counting stats). Shipped values are blended toward the season pool mean, $(m x + k\bar x)/(m + k)$, ranked within the season's rotation pool and within the player's role, and drawn as an "early read" until $m/(m+k) \ge 0.5$. Failures included unassisted 3PM share (r 0.37), corner-three share (0.46), rim FG% (0.54) and raw 3P% (0.55).

Added 2026-12-21, using the same tests (year-to-year r for players with 1000+ minutes in consecutive seasons; $k = \bar m (1 - r)/r$):

| Metric | Year-to-year r | k (minutes) | From |
|---|---|---|---|
| Threes per 100 possessions | 0.91 | 190 | 1996-97 |
| Hockey assists per 36 | 0.79 | 500 | 2013-14 |
| Points saved at the rim per 36 | 0.69 | 860 | 2013-14 |
| Deflections per 36 | 0.70 | 810 | 2015-16 |
| Charges per 36 | 0.64 | 1040 | 2016-17 |

### 6.1 Badges

Built in `analytics/player_profiles/player_badges.py` from the advanced profile and served as `badges` on `GET /players/{id}` (career pool) and `?season=` (that season's rotation pool). A badge is earned when a player's stabilized metric is in the top 10% of the pool and at least half reliable ($m/(m+k) \ge 0.5$); it is *elite* in the top 3%. Each badge reports the number behind it and the rank, never just a label.

| Badge | Metric | Extra condition |
|---|---|---|
| Floor spacer | Threes per 100 | |
| Efficient scorer | Shooting vs league | Usage in the top 60% |
| Shot creator | Self-created makes (top 15%) | Usage in the top 25% |
| Rim attacker | Shots at the rim | |
| Gets to the line | Free throw rate | |
| Table setter | Assist rate | |
| Connector | Hockey assists per 36 | |
| Sure-handed | Turnover rate (lowest 15%) | Usage in the top 40% |
| Rim protector | Points saved at the rim | |
| Shot blocker | Blocks per 100 | |
| Pickpocket | Steals per 100 | |
| Disruptor | Deflections per 36 | |
| Takes charges | Charges per 36 | |
| Glass cleaner | Defensive rebound rate | |
| Offensive rebounder | Offensive rebound rate | |

The usage conditions stop low-volume role players from earning scoring or ball-security badges on a handful of easy possessions.

### 6.2 Draft board outcomes

For past drafts, `GET /draft/prospects?year=` and `GET /draft/{id}` add `nba_player_id`, `nba_value_percentile` (career PVA percentile, §5) and `nba_minutes`, matched by accent- and suffix-insensitive name among NBA players whose first season falls between the year before the draft and three years after it. Ambiguous names are left unmatched.

## 7. Team report: quality and style

`GET /team/{team_id}/{season}/report` (`app/analytics/team_report.py`) separates how good a team was from how it played. It is built once from `teams_historical.parquet`, `team_factors.parquet` (NBA four factors for the team and its opponents, built by `scripts/build_team_factors.py` from the scraper's `team_four_factors` job) and the player PVA columns.

**Quality.** Net rating, plus offense and defense measured against that season's league average and ranked within the season. Expected wins come from a linear fit of win% on net rating over every team with at least 70 games (≈ 0.0304 win% per point of net rating). The all-time percentile ranks net rating against every complete team-season since 1996-97.

**Where the margin came from.** Least-squares fits of offense (and defense) versus league average on the four factors, each centred on that season's league mean:

| Side | eFG% | TOV% | OREB% | FT rate | R² |
|---|---|---|---|---|---|
| Offense | 151.6 | −133.9 | 57.9 | 17.1 | .95 |
| Defense (opponent's) | 149.2 | −123.8 | 58.7 | 18.8 | .98 |

Each factor's contribution is coefficient × (team value − league value), in points per 100 possessions. Whatever the four terms miss is reported as "everything else".

**Who drove it.** Each player's PVA per 36 minus the season's minute-weighted average PVA per 36, times minutes / 36, gives value above an average player in the same minutes. Summed by team and divided by games, it tracks the team's per-game scoring margin at r = .81. The fitted slope (≈ 0.70) rescales every player so the roster total is in real points per game. Players are matched to teams through each season's team abbreviations, so a traded player appears once, with his whole season, on his last team.

**Style.** Six traits (pace, three-point rate, paint points, assisted share, free-throw rate, offensive rebound rate), each in real units, with the league average and a rank among that season's teams. Ranking within the season keeps eras comparable: a fast team in 2001 and a fast team in 2024 both read as fast.

**Lineups.** `/lineup/synergy` players now carry `value_per36`, `value_percentile`, `value_components` and `value_label` from the PVA index. A prospect is valued through his NBA counterpart. The page splits the projection into average team (41 wins) + talent + fit, with talent = projected wins − fit wins − 41.
