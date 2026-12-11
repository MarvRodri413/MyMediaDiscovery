# MyMediaDiscovery

MyMediaDiscovery recommends movies. You type a request in plain English, such as
"a funny movie under two hours", and the app finds matching movies and puts the ones
that fit your taste first. Right now it only handles movies. Shows and books are planned.

## How it works

1. A local language model (Ollama, `qwen3:8b`) turns your request into filters like genre or runtime.
2. The app looks for matching movies in a local database, and asks TMDB for more if it needs them.
3. It ranks the movies using your saved likes and dislikes (or your slider settings).
4. You click Like, Dislike or Not interested, and the app learns for next time.

## Set up

You need Python 3.13, [Ollama](https://ollama.com), and a free
[TMDB API key](https://www.themoviedb.org/settings/api).
You can get the key by making a free account for education purposes.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # then add your key: TMDB_API_KEY=...
ollama pull qwen3:8b               # make sure Ollama is running
```

Never commit `.env`. It is already in `.gitignore`.

## Run it

Web page:

```bash
python -m web.server
```

Open http://127.0.0.1:8000, pick a sample profile or "New user", and type a request.
Try the same request as "New user" and as a sample profile to see the ranking change.

Terminal version:

```bash
python -m user_display.user_display "a funny movie under two hours"
```

## Sample profiles

`sample_profiles/` has three made-up users to test with:

- `comedy_family` likes Toy Story, Finding Nemo and Up, and dislikes The Shining.
- `scifi_action` likes Inception, Interstellar and Mad Max: Fury Road, and dislikes Finding Nemo.
- `crime_drama` likes The Godfather, GoodFellas and Pulp Fiction, and dislikes Up.

A "New user" has no likes or dislikes, so their results stay in the default order.

## Run the tests

```bash
python -m unittest discover -s tests
```

The tests don't need internet, Ollama or a TMDB key. All of them should pass.
`tests/test_sample_profiles.py` compares a saved profile with a new user.

## Checking accuracy with MovieLens

Download `ml-latest-small` from [GroupLens](https://grouplens.org/datasets/movielens/),
unzip it into `data/movielens/ml-latest-small/`, then run:

```bash
python -m recommendation_ranking.score_recommendations_against_movielens --k 10
```

It compares our ranking against popularity and random guessing. Higher is better.

## Folders

- `agent/`: turns a request into filters, finds movies, runs the main loop
- `agent_tools/`: tools the language model can call, plus a command-line tool
- `media_data_sources/`: TMDB client, local database, filter rules, MovieLens loader
- `recommendation_ranking/`: ranking code and the MovieLens accuracy check
- `user_profile/`: saved likes, dislikes and slider settings
- `user_display/`: terminal interface and the safety check
- `web/`: the web page and its server
- `sample_profiles/`: the three test users
- `tests/` and `docs/`: tests and design notes

## Notes

- Ollama must be running, and TMDB needs internet for movies not already saved.
- The safety check is a simple word list, so it can block harmless requests and miss rephrased ones.
- Personal data stays in `data/local/`, which Git ignores.

## More documentation in Docs

- [Agent design](docs/agent-design.md): how the language model is used and why
- [Retrieval and ranking](docs/retrieval-and-ranking.md): how movies are found and ranked
- [Preference settings](docs/explicit-preferences.md): the slider menu
- [Native tools](docs/native-tools.md): tools exposed to the language model
- [Command-line tools](docs/command-line-tools.md): `python -m agent_tools.media` commands
- [Scoring](docs/scoring.md): how scores are calculated
- [Test Runs](docs/test-running.md): the original demo runner
- [Web interface](docs/web-interface.md): how the web page works and what it reuses