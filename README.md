# synthetic-focus-group

Run a focus group with AI participants on any topic, from the command line.

You write down what you want to find out and who should take part. An AI moderator runs the discussion and asks follow-up questions, and the participants respond to the moderator and to each other. You get a report with the main themes, the quotes behind them, and suggested next steps. Afterwards you can interview any participant one-on-one.

It works with Anthropic or OpenAI models. A study with 12 participants takes a few minutes and usually costs between $0.40 and $1.50.

![The top of a report: the research question, the answer, and a short summary](docs/summary.png)

This is from a real run of [`examples/first-year-students.yaml`](examples/first-year-students.yaml). To see all of it, download [`docs/sample-report.html`](docs/sample-report.html) and open it in a browser.

## Get started

You need Python 3.10 or newer.

```bash
git clone https://github.com/kotharisaahil/synthetic-focus-group
cd synthetic-focus-group
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[all]"
```

Do a practice run first. It's free, works offline, and fills the report with placeholder text:

```bash
sfg run examples/first-year-students.yaml --mock
```

For a real run, copy `.env.example` to `.env`, add your Anthropic or OpenAI key, and choose the provider:

```bash
sfg run examples/first-year-students.yaml --provider openai
```

You'll see who is taking part and what it will cost, and nothing starts until you type `yes`.

## Run your own study

### 1. Write the study

```bash
sfg new my-study.yaml
```

This asks a few questions and writes a study file you can edit. You can also start from an example:

| Example | Topic |
|---|---|
| [`first-year-students.yaml`](examples/first-year-students.yaml) | Settling in at university |
| [`office-days-policy.yaml`](examples/office-days-policy.yaml) | Staff reactions to a draft office policy |
| [`city-bus-fares.yaml`](examples/city-bus-fares.yaml) | A public transport proposal, with participants based on US survey respondents |
| [`oat-milk-concept.yaml`](examples/oat-milk-concept.yaml) | A new product idea |
| [`b2b-security-software.yaml`](examples/b2b-security-software.yaml) | Business software, by role and company size |
| [`small-business-banking-es.yaml`](examples/small-business-banking-es.yaml) | A payments service, with the session in Spanish |

### 2. Choose the participants

There are three ways to do this.

**Describe them.** List the traits that matter and how common each one is. The tool fills the seats to match.

```yaml
population:
  - name: role
    type: categorical
    options: {nurses: 60, doctors: 40}
  - name: openness_to_change
    type: scale                    # 1 to 7
    mean: 4
    sd: 1.7
    low_label: prefers things to stay the way they are
    high_label: first to try a new way of doing things
```

**Use your own list.** Point to a CSV with one row per person and an `id` column. Each participant is based on a whole row, so their traits stay together. An optional `profile` column can hold free text about each person.

**Use the included US adults.** These are 306 anonymous respondents from [Twin-2K-500](https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500), a public survey dataset.

```yaml
panel:
  file: us-adults                  # or the path to your own CSV
  where:                           # who qualifies; leave out to include everyone
    age: [18-29, 30-49]

population:
  - name: income
    type: panel_category           # read from the file
    column: income
  - name: travel_mode              # not in the file, so you give the shares
    type: categorical
    options: {drives: 65, mixes: 20, "bus, bike, or walk": 15}
```

`sfg panel show us-adults` lists the columns you can use. To get all 2,058 respondents, run `pip install -e ".[twins]"` and then `sfg panel import-twins`.

### 3. Check it

```bash
sfg check my-study.yaml            # free
sfg check my-study.yaml --review   # also has an AI review your plan (one model call)
```

This shows the participants, the estimated cost, and any questions that are leading, closed, or two questions in one.

### 4. Run it

```bash
sfg run my-study.yaml
sfg run my-study.yaml --quick      # 3 people and 1 topic, for a few cents
```

A study can have 1 to 50 groups of 3 to 12 people. If a run is interrupted, `sfg resume` continues from where it stopped without repeating the calls already made.

### 5. Read the report

Each run gets its own folder in `runs/`. Open `report.html` in a browser. It's a single file that works offline, so you can email it.

![Two themes, each with the number of people who mentioned it, a short description, and quotes](docs/themes.png)

| Section | What it covers |
|---|---|
| Summary | The answer to your research question |
| Main themes | What came up, how many people mentioned it, and their quotes |
| Next steps | Suggested actions, open questions, and who to interview again |
| Responses by question | A short answer to each question, with the transcript |
| Comparing participants | Who mentioned each theme and how ratings changed, grouped by any trait |
| About this study | Participants, reliability checks, and method |

![A grid of themes by participant, grouped by where they live](docs/comparison.png)

The folder also has the report in Markdown, the full transcript, the data as JSON, and a log of every model call.

To rewrite the findings from the same conversation, run `sfg report runs/<folder> --new-findings`.

### 6. Ask follow-up questions

```bash
sfg ask runs/<folder> -p Freya                                  # a live conversation
sfg ask runs/<folder> -p Freya -p Jin "What helped you most?"   # one question to two people
sfg ask runs/<folder> --all "What did you leave out in the group?"
```

Participants remember the discussion and their own answers. Interviews are saved in the run folder.

## How it works

```mermaid
flowchart LR
    A[Study file] --> B[Recruit participants]
    B --> C[Private ratings]
    C --> D[Moderated discussion]
    D --> E[Private ratings again]
    E --> F[Analysis]
    F --> G[Check the evidence]
    G --> H[Report]
    H -.-> I[Follow-up interviews]
```

1. **Recruiting.** Code picks the participants from your study file, so the mix matches what you asked for. The same seed gives the same people. A model then writes a short background for each one.
2. **Private ratings.** If your study has rating questions, participants answer them alone before the discussion and again afterwards.
3. **Discussion.** For each topic, everyone answers the opening question before hearing the others. The moderator then follows up, asks for examples, and brings in people who haven't spoken.
4. **Analysis.** A model writes the themes and picks a quote from each person who raised them.
5. **Evidence check.** Code confirms that every quote matches the transcript word for word. A second model call removes quotes that don't support their theme. The number of people behind each theme is counted from the quotes that remain.

The report also includes reliability checks. They look for ratings that are too similar, ratings that moved together or didn't move at all, and traits that had no effect or too much effect on the answers.

## Study file reference

```yaml
title: Three days in the office
objective: Learn how staff would react to a fixed three-day office week
topic: where and how people get their work done
stimulus: From next quarter, everyone works from...   # optional: something to react to
language: English                                     # optional
names: [Ana, Ben, Carla, Dev, Eli]                    # optional: at least one per seat in a group

groups: 3
group_size: 5
seed: 5                            # change it to get different people

population:                        # types: uniform, normal, lognormal, categorical, scale
  - name: commute
    type: lognormal
    median: 35
    p90: 75
    unit: minutes
  - name: office_value
    type: scale
    mean: 4
    sd: 1.8
    low_label: gets nothing done there
    high_label: does their best work around other people

ratings:                           # optional
  - id: support
    question: How do you feel about this policy overall?
    low_label: strongly against it
    high_label: strongly in favor of it
    expect:                        # optional: a link you expect to see
      - attribute: office_value
        direction: positive

guide:
  - title: Making it workable
    question: What one change to the draft would make the biggest difference?
    probes:
      - Who should decide on exceptions?
    max_turns: 8

models:
  provider: anthropic              # anthropic, openai, or mock
```

If you have survey results for one of your rating questions, add `benchmark: my-survey.csv` to compare them with the participants' ratings. The file needs the columns `item_id`, `value`, and `share`, as in [`examples/benchmark.template.csv`](examples/benchmark.template.csv).

## Limitations

- Participants are AI-generated. Use the results to prepare for research with real people, not to replace it.
- Participants tend to agree with each other more than a real group would, and small groups can't show how common a view is.
- Your study file, and any rows used from your own list, are sent to the model provider. Remove names and contact details first.
- New API accounts often have low rate limits. The tool slows down to stay within them, but check your provider's limits page before a full study.

## Development

```bash
pip install -e ".[dev]"
pytest -q
```

The code is in `src/sfg/`. `cli.py` has the commands, `session.py` runs the study, `agents.py` has the moderator, participants, and analyst, and `page.py` builds the report.

## License and credits

The code is under the [MIT license](LICENSE).

- **Survey data:** `src/sfg/data/us-adults.csv` comes from Twin-2K-500 by Toubia, Gui, Peng, Merlau, Li and Chen ([Marketing Science, 2025](https://doi.org/10.1287/mksc.2025.0262)), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It uses a subset of the people and questions, with profiles written from their answers.
- **Font:** reports use [Plus Jakarta Sans](https://github.com/tokotype/PlusJakartaSans), under the [SIL Open Font License](src/sfg/data/fonts/OFL.txt).
- **Background reading:** Argyle et al., *Out of One, Many: Using Language Models to Simulate Human Samples* (Political Analysis, 2023).
