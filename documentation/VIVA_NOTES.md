# Viva notes (simple English)

## Project in one minute
Students add subjects and exam dates. A **Random Forest** predicts which subject is High/Medium/Low priority.
A **scheduler** turns priorities + free hours into a daily plan. If a student misses a session, the system
**recalculates priorities and proposes a new plan**. An **AI agent** (LLM + tools) lets the student do all this by chatting.

## ML questions
- **Machine Learning:** computers learn patterns from data instead of following hand-written rules.
- **Classification:** predicting a category (High/Medium/Low), not a number.
- **Features / label:** features = inputs (difficulty, days left, quiz score, completion, importance); label = the answer (priority).
- **Train / test split:** train (80%) = the model learns; test (20%) = unseen data to check honestly. We use a fixed random seed so results repeat.
- **Why Random Forest:** many decision trees vote; handles mixed numbers, little tuning, shows feature importance, hard to badly overfit.
- **Overfitting:** model memorises training data and fails on new data. We checked train vs test accuracy and used cross-validation and limited tree depth.
- **Confusion matrix:** table of true vs predicted classes; shows which classes are confused (we see High<->Medium mix-ups, never High<->Low).
- **Precision / recall / F1:** precision = of predicted High, how many were truly High; recall = of true High, how many found; F1 = balance of both. We don't rely on accuracy alone.
- **Baseline:** "always predict the most common class" - the ML model must beat it.
- **Missing values:** filled with the median inside the pipeline (learned from training data only -> no data leakage).
- **Honest limitation:** data is synthetic; labels come from a formula + noise, so the model learns that formula. Logistic Regression scored similar because the formula is mostly linear. Real student data would be needed for real-world claims.

## AI / agent questions
- **LLM:** a large neural network trained on text that predicts the next words; it can follow instructions.
- **Chatbot:** an interface to talk with an LLM. **Agentic AI:** the LLM can also *decide to act* - call tools, see results, and continue.
- **Tool calling:** we describe functions in JSON; the LLM replies "call create_study_plan(4)"; our code runs it and sends back the real result.
- **Our agent loop:** user message -> LLM -> (tool call? run tool -> result -> LLM again) -> final answer. Max 6 steps.
- **Chatbot vs agent:** a chatbot only talks; our agent changes the database (adds subjects, saves plans) and only reports success after the tool returns.
- **Why not LangGraph:** the loop is short enough to write directly; it is the same idea (state + tools + loop) and easier to explain.
- **Safety:** API key stays in .env / memory; reschedule needs the student's approval; tools validate inputs.

## Adaptive rescheduling
Missed minutes are never marked done, so they stay in a subject's "remaining study time". When rescheduling we (1) find missed sessions,
(2) recompute completion % and ML priorities, (3) rebuild plans from tomorrow with the same hour limits, (4) show a proposal, (5) save only after approval.

## Scheduler rules
30-minute blocks; max 60 min per session card; max 2 h per subject per day (when several subjects compete);
study blocks go to the subject with the highest (priority weight x remaining time / days left); 60-min revision the day before each exam;
warning when time is not enough.

## Report outline (use real numbers from models/metrics.json)
Abstract, Introduction, Problem statement, Objectives, Background, Requirements, Architecture, ER diagram (subjects 1-N sessions), Dataset + labelling rule,
Methodology (Random Forest), Results (table, confusion matrix, feature importance from documentation/figures), Limitations, Future work, Conclusion.
