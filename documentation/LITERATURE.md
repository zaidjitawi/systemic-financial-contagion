# Literature and verification log

The research brief listed four URLs as leads. Each was checked on 2026-12-06. Bibliographic entries are in `reports/paper/references.bib`, where each entry is tagged:
* `[web-verified]`: details confirmed online in this project;
* `[standard]`: a canonical reference whose details come from the author's knowledge. Re-check the DOI before formal submission.

## The four leads in the brief

| Lead URL | Outcome | Verified reference |
|---|---|---|
| libertystreeteconomics.newyorkfed.org/2019/06/assessing-contagion-risk-in-the-banking-system/ | The URL returns the blog **front page**, not a post. A search identified the June 2019 two-part series | Duarte, F., Jones, C. & Ruela, F. (2019), "Assessing Contagion Risk in a Financial Network," *Liberty Street Economics*, June 24, 2019; companion "How Large Are Default Spillovers in the U.S. Financial System?" (June 26, 2019). They bound default spillovers with limited data and find the upper bound small for 2002–2007 |
| bankofcanada.ca/2020/09/staff-working-paper-2020-41/ | Loaded | Feinstein, Z. & Hałaj, G. (2020), "Interbank Asset-Liability Networks with Fire Sale Management," Bank of Canada SWP 2020-41, doi:10.34989/swp-2020-41. Uses Canadian supervisory data. Very large funding shocks are unlikely to trigger default cascades, but fire-sale losses can be substantial |
| bis.org/publ/work597.pdf | Loaded (publication page) | Aldasoro, I., Delli Gatti, D. & Faia, E. (2016), "Bank Networks: Contagion, Systemic Risk and Prudential Policy," BIS WP 597. Liquidity requirements reduce systemic risk at some efficiency cost; equity requirements reduce risk with little investment loss |
| IMF WP 2023/173 | The brief's URL path 404s. Search identified the paper | Aikman, D., Beale, D., Brinley-Codd, A., Hüser, A.-C., Covi, G. & Lepore, C. (2023), "Macro-Prudential Stress Test Models: A Survey," IMF WP/23/173 |

## Other references checked online
* Greenwood, Landier & Thesmar (2015), "Vulnerable Banks," *JFE* 115(3), 471–485. **Verified.**
* Anand, Craig & von Peter (2015), "Filling in the Blanks," *Quantitative Finance* 15(4), 625–636. **Verified**, including the max-entropy-understates / minimum-density-overstates result.
* Bardoscia, Battiston, Caccioli & Caldarelli (2015), "DebtRank: A Microscopic Foundation for Shock Propagation," *PLoS ONE* 10(6), e0130406. **Verified.**
* Cont & Schaanning (2017), "Fire Sales, Indirect Contagion and Systemic Stress Testing," Norges Bank WP 2/2017. **Verified as a working paper.** A journal version of this paper was *not* confirmed. The related article Cont & Schaanning (2019), "Monitoring indirect contagion," *JBF* 104, 85–102, is a different paper.

## How the literature is used
| Claim in this project | Supporting literature | Status of our evidence |
|---|---|---|
| Direct contagion is bounded and often small | Glasserman & Young (2015); Duarte et al. (2019) | Consistent: ρ(M) ≪ 1, and the ablation shows a negligible direct channel |
| Fire sales can dominate | Cont & Schaanning (2017); Greenwood et al. (2015); Feinstein & Hałaj (2020) | Consistent; conditional on **calibrated** price impact |
| Max entropy understates contagion | Anand et al. (2015) | Addressed by the reconstruction ensemble; the range is narrow here |
| Liquidity requirements reduce systemic risk | Aldasoro et al. (2016) | Consistent in our stylised policy comparison; costs not modelled |
| Price-impact magnitudes | GLT (2015), Cont & Schaanning (2017) | λ values are *of the order* used there. **Not** estimated from Canadian data |

No numerical result from any paper is reproduced or claimed as our own. OSFI regulatory thresholds (e.g. D-SIB buffers) are **not** used as model inputs. Where a stylised policy uses a number (e.g. +1 pp of RWA), it is labelled hypothetical.
