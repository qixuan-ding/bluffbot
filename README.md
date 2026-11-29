## The Big Idea
This project is building a no-limit texas hold 'em poker bot using ML to play an exploitative strategy against human players.
To achieve this, it's broken down into the following models:
1. Model A: Baseline policy. Uses a Deep CFR algorithm against model snapshots, simple bots, and heads-up GTO benchmarks.
2. Model B: Opponent model. Supervised learning (algorithm TBD) on real player data to predict and classify human decisions at the poker table.
3. Model C: Exploitative model. The plan is to use information from Model A and Model B to create an exploitative strategy.

## Model A
Training is currently in progress. A pilot version trained overnight is currently being conducted to determine the validity of the experiment and tune training parameters.

## PPO Proof of Concept
The earliest proof-of-concept model, which established the poker environment and basic training files. Tested a PPO model with very few training steps. Decided to pivot to Deep CFR after experimentation.
