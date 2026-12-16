"""Assemble the MUST-format thesis (Public format, six chapters) from the final thesis's sources in src/.

The text is moved, not rewritten: each block below is a line range of a source file. New text (the conceptual
framework, research questions, hypotheses, the assessment design, the recommendations and the chapter
introductions) is written here. The generated chapter files are then edited by hand for the past tense, so this
script is a record of the split, not to be re-run over the edited files.
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "src"
_cache = {}


def L(name, a, b):
    """Lines a..b (1-based, inclusive) of src/<name>.tex."""
    if name not in _cache:
        _cache[name] = (SRC / f"{name}.tex").read_text().splitlines()
    return "\n".join(_cache[name][a - 1:b]) + "\n"


MAIN, D, S1, S2 = "thesis_final", "ch4_design_predictions", "ch4_stage1", "ch4_stage2"


def write(name, *parts):
    (HERE / f"{name}.tex").write_text("".join(parts))
    print("wrote", name)


# ------------------------------------------------------------------------------------------------ Chapter 1
CONCEPTUAL = r"""
		\section{Conceptual framework} \label{sec:conceptual}
			Figure~\ref{fig:conceptual} shows how the parts of the framework relate. Two kinds of data enter: the players'
			match data, from which their points are predicted, and the selection history of the opponents (in a pooled
			contest, of the field), from which their plausible teams are simulated. The predictions give each player's
			expected points and the covariance of all players' points; the opponent model gives the opponent's plausible
			line-ups with their probabilities. Together they define the benchmark our team must beat, a random score
			whose level is calibrated on the earlier gameweeks. The optimizer then chooses the squad, transfers, hits,
			starting eleven and captain that maximise the probability of beating the benchmark, within the rules of the
			game. The outcome of each gameweek is a win, draw or loss, and the framework is judged by the wins it
			collects over the season against a manager who simply maximises expected points.

			\begin{figure}[ht]
				\centering
				\begin{tikzpicture}[
						box/.style={draw, rounded corners=2pt, align=center, font=\small, text width=3.9cm,
							minimum height=1.25cm, inner sep=3pt},
						arr/.style={-{Stealth[length=2.2mm]}, thick}]
					% data (left), models (middle), benchmark and decision (right)
					\node[box] (pdata) at (0,0) {Player match data\\(FPL, results, odds)};
					\node[box] (odata) at (0,-2.2) {Opponents' selection\\history (league, field)};
					\node[box] (pred) at (4.95,0) {Structural predictor\\$\mu_\delta$, $\Sigma_\delta$};
					\node[box] (opp) at (4.95,-2.2) {Bayesian opponent\\model: line-ups $\mathbb{W}_o$};
					\node[box] (bench) at (9.9,-1.1) {Benchmark $G^{(r)}$,\\calibrated on past weeks};
					\node[box] (opt) at (9.9,-3.6) {Mean-variance MIQP:\\squad, transfers, hits,\\XI and captain};
					\node[box] (out) at (4.95,-4.9) {Gameweek result:\\win, draw or loss};
					\node[box] (eval) at (0,-4.9) {Season: wins and H2H\\points against the baseline};
					\draw[arr] (pdata) -- (pred);
					\draw[arr] (odata) -- (opp);
					\draw[arr] (pred) -- (opp);
					\draw[arr] (pred.east) -- (bench.north west);
					\draw[arr] (opp.east) -- (bench.south west);
					\draw[arr] (bench) -- (opt);
					\draw[arr] (opt.south) |- (out.east);
					\draw[arr] (out) -- (eval);
				\end{tikzpicture}
				\caption{The conceptual framework of the study: the data, the two models they feed, the benchmark, the
					weekly optimization (which also uses $\mu_\delta$ and $\Sigma_\delta$) and the outcome by which it is assessed.}
				\label{fig:conceptual}
			\end{figure}
"""

QUESTIONS = r"""
		\section{Research questions} \label{sec:questions}
			The specific objectives lead to the following research questions:
			\begin{enumerate}
				\renewcommand{\labelenumi}{(\roman{enumi})}
				\item How can the weekly decision of an H2H manager be formulated as the maximisation of the probability of
				beating a random benchmark, and solved within the rules of the FPL?
				\item How well can an opponent's squad, starting eleven and captain be predicted from his selection history
				with Bayesian models and copulas?
				\item How accurately, and how well calibrated, can the players' points and their covariance be predicted
				before the deadline?
				\item How should the squad, transfers, hits, starting eleven and captain be chosen each gameweek to beat a
				known opponent?
				\item Does the framework win more H2H matches over a season than a manager who maximises expected points?
			\end{enumerate}

		\section{Hypotheses} \label{sec:hypotheses}
			Research question~(v) was tested as the following hypotheses, for each version of the mean-variance manager:
			\begin{description}
				\item[$H_0$:] over a season, the mean-variance manager collects no more H2H points per gameweek than the
				manager who maximises expected points;
				\item[$H_1$:] the mean-variance manager collects more H2H points per gameweek than that manager.
			\end{description}
"""

JUSTIFICATION_HEAD = r"""
		\section{Justification and significance of the study} \label{sec:significance}
			The methods that exist for choosing fantasy teams against a random benchmark were built for daily contests,
			in which a manager picks a new team every round against a large field of entries~\cite{haugh2021play}. The
			H2H competition of the FPL differs in three ways that these methods do not address: the manager carries a
			squad from week to week and pays for extra transfers, he faces one known opponent instead of a field, and
			the opponent's past choices are observed. A framework that handles these features, and an assessment of it on
			real seasons, was therefore needed.

"""


def chapter1():
	main = L(MAIN, 265, 350)
	lines = main.splitlines(keepends=True)
	text = "".join(lines)
	# the specific objectives: past tense, as the study is complete
	text = text.replace("The specific objectives of this study will be:", "The specific objectives of this study were:")
	# split at the sections: Background, Statement, Objectives, Scope, Significance
	i_obj = text.index("\t\t\\section{Objectives}")
	i_scope = text.index("\t\t\\section{Scope}")
	i_sig = text.index("\t\t\\section{Significance of the study}")
	head, objectives, scope, significance = text[:i_obj], text[i_obj:i_scope], text[i_scope:i_sig], text[i_sig:]
	significance = significance.replace("\t\t\\section{Significance of the study}\n", JUSTIFICATION_HEAD, 1)
	write("ch1_introduction",
	      "% Chapter 1 (MUST Public format): background, problem, conceptual framework, objectives, research questions,\n"
	      "% hypotheses, justification and significance, scope. The theory of the old Section 1.6 is in Chapter 2.\n",
	      head, CONCEPTUAL, "\n", objectives, QUESTIONS, "\n", significance, "\n", scope)


# ------------------------------------------------------------------------------------------------ Chapter 2
def chapter2():
	lit = L(MAIN, 994, 1021)
	theory = L(MAIN, 351, 991)
	theory = theory.replace("\\section{Basic Definitions and Important Theories}",
	                        "\\section{Theoretical background} \\label{sec:theory}", 1)
	write("ch2_literature",
	      "% Chapter 2 (MUST Public format): the literature review, then the theory the methods rest on (moved from\n"
	      "% the old Section 1.6, unchanged).\n",
	      "\t\\chapter{Literature Review and Theoretical Background} \\label{chap:literature}\n",
	      "\t\t\\section{Fantasy sports and team selection} \\label{sec:lit}\n", lit, "\n", theory)


# ------------------------------------------------------------------------------------------------ Chapter 3
CH3_INTRO = r"""\chapter{Materials and Methods} \label{chap:formulation} \label{chap:methods}

This chapter describes how the study was carried out. After the data and the design of the study, the sections follow
the specific objectives: the formulation of the weekly problem (Objective~\ref{obj:formulate}), the prediction of the
players' points (Objective~\ref{obj:predict}), the model of the opponents (Objective~\ref{obj:opponents}), the solution
of the problem as weekly transfers and team selections (Objectives~\ref{obj:formulate} and~\ref{obj:transfers}), and
the assessment of the framework (Objective~\ref{obj:assess}). The order follows the dependence between the parts: the
opponent model uses the players' predicted points, and the solution uses both.

% ----------------------------------------------------------------------------------------------------------------
\section{Data and study design}
\label{sec:design}

The study had two stages. Stage~1 implemented the method of Haugh and Singal~\cite{haugh2021play} in the setting it
was designed for, a pooled contest with a field of entries (FantasyGo, 2023-24). Stage~2 adapted it to the
head-to-head (H2H) league of the FPL (2024-25), the problem of this dissertation, and applied it to every team of a
real league. In both stages the mean-variance optimizer (MVT) was compared with a baseline that maximises expected
points.

\subsection{Data and information set}
\label{sec:design-data}

"""

CODE_AVAIL = r"""
\paragraph{Code and data availability.} The code, the input data and the notebooks of the study are publicly available
at \url{https://github.com/ilyandho/FPL-H2H-Optimizer}; the repository's \texttt{README.md} describes how to reproduce
the results.
"""

FORMULATION_HEAD = r"""
% ----------------------------------------------------------------------------------------------------------------
\section{Formulating the weekly problem (Objective~\ref{obj:formulate})}
\label{sec:formulation}

"""

PREDICT_HEAD = r"""
% ----------------------------------------------------------------------------------------------------------------
\section{Predicting player performance (Objective~\ref{obj:predict})} \label{sec:delta} \label{sec:predictions}

The optimizer needs, for every player $i$ with a fixture in gameweek $t$, the mean $\mu_{\delta,i}$ of his points
$\delta_i$ and the covariance matrix $\Sigma_\delta$ of all players' points. Both were estimated before the deadline
from the gameweeks before $t$ (walk-forward), with the previous season added to the training data. The same
predictor, with the same features and settings, was used in both seasons. It is \emph{structural}: instead of
learning a player's points directly from a feature vector, it predicts each event the FPL awards points for, with a
model suited to that event, and combines the predictions through the scoring rules.
"""

OPPONENT_HEAD = r"""
% ----------------------------------------------------------------------------------------------------------------
"""

SOLUTION_IMPL = r"""
\subsection{Implementation} \label{sec:design-method}

"""

ASSESS = r"""
% ----------------------------------------------------------------------------------------------------------------
\section{Assessing the framework (Objective~\ref{obj:assess})}
\label{sec:assessment}

\subsection{The baseline}
\label{sec:design-baseline}

"""

ASSESS_MEASURES = r"""
\subsection{Managers, measures and tests}
\label{sec:design-measures}

In the H2H league every manager was run for each of the 20 teams of the league, from the team's own gameweek-5 squad
against its own opponents over gameweeks 6--38. The managers compared were the baseline; the MVT without the
calibration of the benchmark and the calibrated MVT, each allowed at most 0, 1 or 2 hits a gameweek; hold; and the
team's real manager. As a supporting comparison the baseline was also run with at most 1 or 2 hits. The comparisons
left out the 92 team-weeks in which the opponent played a chip, which the automated managers do not use, leaving 568.
Each manager was measured by its wins, draws and losses, its H2H points per gameweek (three for a win, one for a
draw), its points per gameweek, and the rank it would have reached in the league table in place of the team's real
manager. Two managers were compared by their paired difference in H2H points per team-week. Its 95\% interval and
its $p$-value came from a circular block bootstrap with 10{,}000 draws, which resampled blocks of four consecutive
gameweeks jointly over the 20 teams, so that the dependence between the teams of a gameweek and between
neighbouring gameweeks was kept. The estimated probabilities of winning were checked by comparing the mean $\hat
P(Y>0)$ with the share of matches won and by the Brier score.

In FantasyGo each method entered one team in each of the 29 contests, scored on the realised points against the
real field. The measures were the difference from the baseline in points per contest, with a 95\% bootstrap interval
over the contests, the mean percentile in the field, the number of top-ten finishes, and the prizes net of the R20
entry fee; the model's mean probability of a top-ten finish was compared with the share of contests in which it
happened.

The hypotheses of Section~\ref{sec:hypotheses} were tested, for each version of the MVT, by its paired difference
from the baseline in H2H points per gameweek, one-sided at the 5\% level.
"""


def chapter3():
	parts = [CH3_INTRO,
	         L(D, 26, 54), "\n", L(D, 56, 63),
	         FORMULATION_HEAD, L("ch3_problem", 4, 131), "\n", L("ch3_objectives", 4, 60),
	         PREDICT_HEAD, "\n", L(D, 130, 228), "\n",
	         L("ch3_delta", 40, 65), "\n",
	         "\\paragraph{The covariance in practice.} \\label{sec:pred-use} ", L(D, 407, 415), "\n",
	         OPPONENT_HEAD, L("ch3_benchmark", 6, 314),
	         # the FantasyGo field: the summary of ch3_benchmark, then the full description from Stage 1
	         L("ch3_benchmark", 315, 328), "\n", L(S1, 39, 51), "\n", L(S1, 71, 86), "\n",
	         # the opponent model in the league as run
	         "\\subsection{The opponent model in the league} \\label{sec:s2-opponent-method}\n\n", L(S2, 34, 42), "\n",
	         L("ch3_benchmark", 329, 349), "\n", L(S1, 118, 125), "\n",
	         # the solution: theory, the head-to-head and FantasyGo algorithms, then the implementation of both stages
	         L("ch3_solution", 5, 99), "\n",
	         SOLUTION_IMPL, L(D, 68, 97), "\n",
	         L("ch3_solution", 100, 131), "\n", L(S2, 12, 28), "\n",
	         L("ch3_solution", 133, 161), "\n", L(S1, 10, 13), "\n", L(S1, 18, 34), "\n",
	         ASSESS, L(D, 102, 118), ASSESS_MEASURES]
	write("ch3_methods", "% Chapter 3 (MUST Public format): materials and methods, by specific objective.\n", *parts)


# ------------------------------------------------------------------------------------------------ Chapter 4
CH4_INTRO = r"""\chapter{Results} \label{ch:results}

This chapter reports the results in the order of Chapter~\ref{chap:methods}. Stage~1 covered the 29 FantasyGo contests
of 2023-24 with 203 to 342 entries each (median 261); Stage~2 covered the 20 teams of the H2H league over gameweeks
6--38 of 2024-25, 660 team-weeks, of which the 568 without an opponent's chip enter the comparisons between managers.

% ----------------------------------------------------------------------------------------------------------------
\section{Player performance predictions (Objective~\ref{obj:predict})}
\label{sec:res-predictions}

"""

RES_OPP_HEAD = r"""
% ----------------------------------------------------------------------------------------------------------------
\section{The opponent and field models (Objective~\ref{obj:opponents})}
\label{sec:res-opponents}

\subsection{The FantasyGo field}
\label{sec:s1-field}

\paragraph{The selection model.} """

RES_S2_OPP = r"""
\subsection{The opponents in the H2H league}
\label{sec:s2-opponent}

"""

RES_DECISIONS = r"""
% ----------------------------------------------------------------------------------------------------------------
\section{The weekly decisions (Objectives~\ref{obj:formulate} and~\ref{obj:transfers})}
\label{sec:res-decisions}

\subsection{A FantasyGo gameweek}
\label{sec:s1-worked}

"""

RES_ASSESS = r"""
% ----------------------------------------------------------------------------------------------------------------
\section{The framework against the baseline (Objective~\ref{obj:assess})}
\label{sec:res-assessment}

\subsection{FantasyGo}
\label{sec:s1-results}

"""


def chapter4():
	s1_sel = L(S1, 51, 60).split("% NEW: convergence and coefficients (outputs/23-24/selection/league_models.pkl)\n", 1)[1]
	s1_avail = L(S1, 86, 89)
	s1_avail = "\\paragraph{Availability and double gameweeks.} " + s1_avail[s1_avail.index("Both exponents"):]
	parts = [CH4_INTRO,
	         "\\subsection{Accuracy}\n\\label{sec:pred-accuracy}\n\n", L(D, 233, 401), "\n",
	         "\\subsection{The covariance matrix $\\Sigma_\\delta$}\n\\label{sec:res-sigma}\n\n", L(D, 417, 478), "\n",
	         RES_OPP_HEAD, s1_sel, "\n", L(S1, 62, 69), "\n", s1_avail, "\n", L(S1, 91, 115), "\n",
	         RES_S2_OPP, "\\paragraph{The plausible squads.} ", L(S2, 42, 45).split("transfers and squad value are kept, and each is weighted by the line-up and captain model of \\S\\ref{sec:lineups}. ", 1)[-1], "\n",
	         L(S2, 47, 314), "\n", L(S2, 316, 383), "\n",
	         RES_DECISIONS, L(S1, 131, 148), "\n",
	         "\\subsection{An H2H gameweek}\n\\label{sec:s2-worked}\n\n", L(S2, 389, 396), "\n",
	         RES_ASSESS, L(S1, 154, 232), "\n",
	         "\\subsection{The H2H league}\n\\label{sec:s2-season}\n\n", L(S2, 408, 495), "\n",
	         L(S2, 497, 523)]
	write("ch4_results", "% Chapter 4 (MUST Public format): results, by specific objective.\n", *parts)


# ------------------------------------------------------------------------------------------------ Chapter 5
CH5_INTRO = r"""\chapter{Discussion} \label{chap:discussion} \label{sec:discussion}

This chapter interprets the results of Chapter~\ref{ch:results} by specific objective, in the same order, and then
states the limitations of the study.

\section{Player performance predictions (Objective~\ref{obj:predict})}
\label{sec:disc-predictions}

The structural predictor was more accurate than both the player's own season mean and the direct machine-learning
predictor in every gameweek of both seasons, and it was calibrated across its range, the top included. Its errors
were, however, largely irreducible: given that a player played, his points were mostly noise relative to what could
be known before the match. Two shortcomings mattered for the optimizers. The players real managers picked outscored
their predictions, because the managers knew late team news that the predictions, made about 40 hours before the
deadline, did not; and the errors had heavier tails than the normal model assumes.

\section{The opponent and field models (Objective~\ref{obj:opponents})}
\label{sec:disc-opponents}

"""

DISC_DECISIONS = r"""
\section{The weekly decisions (Objectives~\ref{obj:formulate} and~\ref{obj:transfers})}
\label{sec:disc-decisions}

"""

DISC_ASSESS = r"""
\section{The framework against the baseline (Objective~\ref{obj:assess})}
\label{sec:disc-assessment}

"""

HYPOTHESIS = r"""
\paragraph{The hypotheses.} The null hypothesis of Section~\ref{sec:hypotheses} was rejected for the MVT allowed hits:
the calibrated MVT with at most one hit collected 0.195 H2H points per gameweek more than the baseline ($p<0.001$),
the uncalibrated MVT with at most one hit 0.164 more ($p=0.045$) and the calibrated MVT with at most two hits 0.139
more ($p=0.043$). It was not rejected for the MVT without hits, and against a baseline allowed the same hits the
calibrated MVT's advantage of 0.055 H2H points per gameweek was not significant ($p=0.41$).
"""

DISC_STAGE1 = r"""
\paragraph{Stage~1 in brief.} """


def chapter5():
	parts = [CH5_INTRO,
	         L(S2, 574, 584), "\n", L(S2, 593, 598), "\n",
	         DISC_DECISIONS, L(S2, 398, 402).replace("The example shows what the variance term does in H2H.",
	                                                 "\\paragraph{Covering and differentiation.} The worked gameweeks show what the variance term does in H2H.", 1), "\n",
	         L(S2, 586, 591), "\n", L(S2, 539, 571), "\n",
	         DISC_ASSESS, L(S2, 529, 537), HYPOTHESIS, DISC_STAGE1, L(S1, 238, 243), "\n",
	         "\\section{Achievement of the objectives}\n\\label{sec:disc-objectives}\n\n", L(S2, 600, 611), "\n",
	         "\\section{Limitations}\n\\label{sec:limitations}\n\n", L(S2, 615, 631)]
	write("ch5_discussion", "% Chapter 5 (MUST Public format): discussion, by specific objective.\n", *parts)


# ------------------------------------------------------------------------------------------------ Chapter 6
RECOMMEND = r"""
\section{Recommendations}
\label{sec:recommendations}

\subsection{Recommendations for practice}
\label{sec:rec-practice}

The results support the following recommendations to FPL head-to-head managers and to those who build tools for
them.
\begin{enumerate}
	\item Choose the team against the opponent, not only for expected points. Against a known opponent, the
	probability of winning depends on the overlap with his likely players: when the team is expected to win it pays
	to cover the opponent's players, and when it is expected to lose, to differ from them.
	\item Take a transfer hit when it raises the probability of winning the match by a clear margin. In the league
	studied, allowing one hit a gameweek was the largest single source of extra wins, both for the optimizer and for
	the expected-points baseline.
	\item Treat a model's probability of winning with caution. The players real managers pick outscore the
	predictions, so a benchmark built from the predictions is too low; shifting it by the gap of the earlier
	gameweeks made the probabilities honest.
	\item To anticipate an opponent's squad, start from his previous squad: managers kept 91\% of their players from
	one gameweek to the next, and holding the previous squad predicted the real one better than the Bayesian model.
	\item In pooled contests that pay only the top places, do not expect a single variance-seeking entry to pay; the
	gains reported for such contests come from many diversified entries.
\end{enumerate}

\subsection{Recommendations for further research}
\label{sec:conc-future}

"""


def chapter6():
	c = "ch5_conclusion"
	summary = L(c, 7, 29).replace("\\section{Summary}\n\\label{sec:conc-summary}",
	                              "\\section{Conclusion}\n\\label{sec:conc-summary}", 1)
	findings = L(c, 31, 63).replace("\\section{Main findings}", "\\subsection{Main findings}", 1)
	write("ch6_conclusion",
	      "% Chapter 6 (MUST Public format): conclusion and recommendations.\n",
	      "\\chapter{Conclusion and Recommendations}\n\\label{ch:conclusion}\n\n", summary, "\n", findings, RECOMMEND,
	      L(c, 69, 83))


def appendices():
	write("appA_copulas", L(MAIN, 1041, 1152))
	(HERE / "appB_portfolio.tex").write_text((SRC / "appA_portfolio.tex").read_text())


if __name__ == "__main__":
	import sys
	if "--force" not in sys.argv:  # the chapter files have been edited by hand since; re-running would undo that
		sys.exit("refusing to overwrite the hand-edited chapters; pass --force to rebuild from src/")
	chapter1(); chapter2(); chapter3(); chapter4(); chapter5(); chapter6(); appendices()
