# AReno Community Meeting #9

Date: 2026-12-25
Recording duration: 16 minutes 11 seconds
Format: Online community meeting

## Meeting Summary

The meeting reviewed the AReno 0.13.0 release, which adds documentation, Recipes, and an LRC algorithm. The RSI (Recursive Self-Improvement) experiment is still under testing; its main blocker is the tool-calling capability required for agentic training. The team discussed a path to make AReno a native RSI framework: a harness-driven model calls its own `train` interface to update its weights, with the call wrapped as a Skill. Community updates covered the December 30 Beijing University of Technology talk, the January 8 Westlake University booth, and ongoing work on one-click notebooks.

## Agenda

### 1. AReno 0.13.0 and RSI Progress

- AReno 0.13.0 was released this week, adding documentation, Recipes, and an LRC algorithm; the full name and source of the LRC algorithm still need verification.
- The RSI experiment is still under testing. The meeting noted that agentic training lacks tool-calling support: the model repeatedly reports that it lacks the capability and returns text only, so training cannot proceed.
- The team is adding agentic support and plans to validate the end-to-end flow with an existing runnable example such as the stone-taking game, reusing the working checkpoint-saving capability.
- Earlier evaluation tasks or evaluation design had issues: scores did not change before and after training (both 0 or both very high). The immediate priority is to get the train–save–evaluate loop working, then observe results.
- An end-to-end demo is expected next week or the week after (date to be confirmed). He noted that a complete end-to-end example would make the work easier to understand.

### 2. Native RSI Approach in AReno

- RSI aims to reduce human involvement in recursive self-improvement. People currently participate in AI infrastructure R&D, AI training, and building self-improving systems, becoming a bottleneck in the evolution loop.
- The team envisions AReno as a native RSI framework: AReno Serve exposes a `train` interface; a harness-driven model calls its own `train` interface to update its weights, and the `train` call is packaged as a Skill.
- A key constraint is that self-training must not rely on an external model or external harness; otherwise it would not be recursive self-improvement.
- Training-related Skills implemented so far include dataset preparation, training the model itself, serve, rollout, and evaluation. Existing Skills also include framework-code modification, profiling, and launching training jobs.
- A launch script accepts a checkpoint and a prompt to start the harness for recursive experiments; saving the trained checkpoint is supported. A high-precision division task was also mentioned as a simple example.
- It can run on a local Mac, DGX Spark, or an 8-GPU machine. The meeting recommended Ling-3.0-tiny (about 1.3B active parameters) or a 4B model; the 9B model is slow at inference and makes evaluation very slow.
- Thinking mode is not fully disabled yet. The prompt can instruct the model not to add thinking when calling itself; an option such as `--no-thinking` or `--disable-thinking` is planned.
- The runtime environment should be checked for GitHub access; if access is unavailable, assets can be downloaded locally in advance.

### 3. Beijing University of Technology Event

- A talk is planned at Beijing University of Technology on December 30 (as mentioned in the meeting), with an estimated 100–200 attendees and about 36% graduate students; the audience has mixed backgrounds (final numbers subject to registration/attendance).
- Preliminary survey and communication showed that students mainly ask “why participate in open source,” “why participate in open-source AI,” and “how open-source experience helps with further study and jobs.” They have not reached the stage of running models, so the session will focus on motivation and pathways rather than deep hands-on practice.
- Topics include “open-source opportunities in the AI era” and “how open-source experience supports further study and job seeking,” and address common student questions: how to make a first open-source contribution, how to find suitable projects and mentors, limited time and energy, unfamiliar rules, and unclear returns.
- The team suggested selecting 1–2 notebooks that can run directly on Colab for graduate students who are interested; this suggestion is not final, and whether and how to include them is still to be confirmed.
- Event approval and final arrangements are still being confirmed.

### 4. Westlake University Event and Community Materials

- The team has communicated with the Westlake University contact and set up a group, and is preparing related materials.
- Roll-up banners and flyers have been printed, and reimbursement has been followed up; the team plans to run a booth on January 8.
- Venue arrangements and material quantities still need confirmation.

### 5. Notebooks and Tutorials

- Notebook work has been a focus over the past week or two. Two runnable examples are ready; source files have been submitted to the GitHub repository but have not yet been published to the target platforms.
- The plan is to add a separate README to the AReno repository with a table of all notebooks and one-click Colab links.
- Next, the notebook production process will be streamlined; the team will also assess which examples fit community events.

### 6. Future Content Direction

- He has been reading post-training practice articles from small foreign labs. The articles are fairly complete and cover models such as 9B and 27B, plus a local fine-tuning case written for non-technical users; they have strong engagement on social media.
- The team believes the next stage needs a more complete end-to-end case around RSI and post-training, rather than only internal runs. He will organize the articles and share them with the team, and try the workflow on a Mac mini.
- In the near term, the team will first get the RSI pipeline working internally, then discuss how to package it as a shareable case.

## Decisions

- Build on the released AReno 0.13.0 by continuing to expand documentation and Recipes.
- Prioritize adding tool-calling support for agentic training and getting the RSI end-to-end pipeline working; do not treat next-step performance gains as a current conclusion.
- The Beijing University of Technology talk will focus on why to participate in open source and how it relates to further study and jobs, without deep hands-on practice; whether to include 1–2 notebooks remains undecided.
- Proceed with the January 8 Westlake University booth; materials have been printed.
- Continue organizing notebooks into a table-style README and add one-click Colab links.
- Prepare a more complete end-to-end case around small-model post-training and RSI in the next stage.

## Action Items

- He: try the RSI workflow on a Mac mini and provide feedback; organize and share small-model post-training practice articles with the team; select 1–2 one-click notebooks for the Beijing University of Technology event to evaluate (whether to use them to be confirmed).
- RSI / AReno developers: add tool-calling support for agentic training and run the stone-taking game example end to end; add an option to disable thinking; document checkpoint saving and evaluation.
- He and Qimeng: publish the two completed notebooks to the target platforms, create the notebook table README with Colab links, and streamline future notebook production.
- Community operations: confirm the approval, time, and format of the December 30 Beijing University of Technology event; follow up on the January 8 Westlake University booth and materials.
- Relevant owners: confirm the full name and source of the LRC algorithm.

## Open Questions

- When will tool-calling support be available for agentic training? Can the stone-taking game example become the first stable end-to-end RSI demo?
- How should evaluation be designed so that score changes before and after training are observable, rather than always 0 or always high?
- Should the Beijing University of Technology event include 1–2 notebooks, and in what form?
- Which small model and task should be used for the next end-to-end case, and how can it become a complete shareable story?
- What are the exact name, source, and usage of the LRC algorithm?

## Next Meeting

Date: TBD. Suggested topics include the RSI end-to-end demo, agentic tool-calling support, the Beijing University of Technology and Westlake University events, notebook publication, and the small-model post-training case.
