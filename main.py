
import pandas as pd
import glob
import json
import os
import re
import time
import random
import chardet
import torch.nn.utils as nn_utils
import threading
import multiprocessing as mp
import concurrent.futures

"""
Mutliprocesing threadning HERE
Mutliprocesing threadning HERE
Mutliprocesing threadning HERE
Mutliprocesing threadning HERE
"""

"""
criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

z = torch.cat([x1, x2, x1 - x2, x1 * x2], dim=-1)
out = self.output_fc(z)  # head must expect 4*hidden_dim

self.output_fc = nn.Sequential(
    nn.LayerNorm(4*hidden_dim),
    nn.Linear(4*hidden_dim, hidden_dim),
    nn.ReLU(),
    nn.Linear(hidden_dim, 2)
)

"""

"""
INIT BEST OFFICIAL ONE
"""


# Check nan or null values in csv data
# form_scaled = scalar_Form(FORM)
# Check nan or null values in csv data

# Check nan or null values in csv data
# form_scaled = scalar_Form(FORM)
# Check nan or null values in csv data

# 558 matches in total
# 558 matches in total
# 558 matches in total
# 558 matches in total

CREATE_DATA = False  # last->228 new->coming soon
CREATE_DATA_REVERS = False  # check if last folder is empty and remove it
BATCH_SIZE = 2  0  # 20
history_amount = 3  # How many recent matches to retrieve
LOAD_MODEL = False
SHUFFLE_PLAYERS = "shuffle"  # shuffle or static or sort

# 1300 ITERATIONS 20 batch size
# NEXT ITER(0) 75 batch size

"""
| Train Accuracy | Validation Accuracy | What it Means                                        |
| -------------- | ------------------- | ---------------------------------------------------- |
| 100%           | 60%                 | Severe overfitting                                   |
| 95%            | 92%                 | Good generalization                                  |
| 85%            | 60%                 | Still overfitting (and underperforming)              |
| 80%            | 80%                 | Perfect balance (but maybe underfit if both are low) |

"""
DATA_FOLDERS = 400
TEST_AMOUNT = DATA_FOLDERS // BATCH_SIZE
AVG_ACC_TO_STOP_PROCENT = 9  5######90 #101 or higher means not use it (90% is a good value)
"""
AI prefer 90% ACC i prefer 95% ACC
"""

# saw - fnatic - g2 - mouz - faze - natus vincere - big - furia - ence - nrg - og - 9ine - liquid - spirit - legacy - ruby - Astralis - HEROIC - BetBoom - vitality - m80

WAIT_TIME = 0.1

# STEPS
# std -> (1500)
# gated2 -> (1400)
# normed -> (1533)
# mix -> (1686)
# ortho -> (1200)

"""
import math

year, month, day, hour = 2025, 8, 15, 14

# Cyclical encoding for month/day/hour
month_sin = math.sin(2 * math.pi * month / 12)
month_cos = math.cos(2 * math.pi * month / 12)

day_sin = math.sin(2 * math.pi * day / 31)
day_cos = math.cos(2 * math.pi * day / 31)

hour_sin = math.sin(2 * math.pi * hour / 24)
hour_cos = math.cos(2 * math.pi * hour / 24)

# Year stays as a raw value (or normalize if needed)
vector = [float(year), month_sin, month_cos, day_sin, day_cos, hour_sin, hour_cos]

print(vector)
"""

"""
Rank (best → worst, for generalization & stability)
ortho      -> more layers its will not overfit test it <<<<<<<<<<<<<<<<<<<<<
normed
mix
gated2
std
"""

"""
Below you see names of 5 AI models each one has diffrent predictions wich team win in % and you see if the prediction was right or wrong.
Youre task is to rank them all.
rank based on win rate and based how accurate was the prediction for example if pred was 10% and team has win or pred was 50% but team lost so that is bad it should be the opposite.
"""

"""
TRY 2 layers and 32 neurons
TRY 2 layers and 32 neurons
TRY 2 layers and 32 neurons
More layers and less neurons less chance to overfit
Less layers more neurons = overfit
"""

"""
STD
500 vs CYBERSHOKE -> 500 32%
fnatic vs betboom -> betboom 25%
ARCRED vs sangal -> sangal 28%
vitality vs liquid -> Vitality 28%
ShindeN vs Yawara -> ShindeN 22%
oddik vs sharks -> sharks 1%
Passion UA vs Ninjas in Pyjamas -> Passion UA 36%
CYBERSHOKE vs Sangal -> sangal 18%
hotu vs 9ine -> 9ine 22%
big vs betclic -> big 42%
hotu vs ruby -> ruby 28%
spirit vs virtus.pro -> spirit 36%
Partizan vs Sashi -> Sashiv 29%

GATED2
500 vs CYBERSHOKE -> 500 32%
fnatic vs betboom -> fnatic 36%
ARCRED vs sangal -> sangal 32%
vitality vs liquid -> vitality 35%
ShindeN vs Yawara -> ShindeN 7%
oddik vs sharks -> sharks 20%
Passion UA vs Ninjas in Pyjamas -> Passion UA 32%
CYBERSHOKE vs Sangal -> Sangal 19%
hotu vs 9ine -> 9ine 5%
big vs betclic -> big 33%
hotu vs ruby -> hotu 43%
spirit vs virtus.pro -> spirit 37%
Partizan vs Sashi -> Sashi 45%

NORMED 
500 vs CYBERSHOKE -> CYBERSHOKE 22%
fnatic vs betboom -> fnatic 10%
ARCRED vs sangal -> sangal 20%
vitality vs liquid -> vitality 43%
ShindeN vs Yawara -> ShindeN 38%
oddik vs sharks -> sharks 9%
Passion UA vs Ninjas in Pyjamas -> Passion UA 43%
CYBERSHOKE vs Sangal -> CYBERSHOKE 29%
hotu vs 9ine -> hotu 38$
big vs betclic -> big 11%
hotu vs ruby -> hotu 36%
spirit vs virtus.pro -> spirit 41%
Partizan vs Sashi -> Sashi 47%

MIX
500 vs CYBERSHOKE -> 500 29%
fnatic vs betboom -> betboom 8%
ARCRED vs sangal -> sangal 9%
vitality vs liquid -> vitality 39%
ShindeN vs Yawara -> ShindeN 8%
oddik vs sharks -> oddik 1%
Passion UA vs Ninjas in Pyjamas -> Passion UA 44%
CYBERSHOKE vs Sangal -> CYBERSHOKE 3%
hotu vs 9ine -> 9ine 26%
big vs betclic -> big 34%
hotu vs ruby -> hotu 27%
spirit vs virtus.pro -> spirit 36%
Partizan vs Sashi -> Sashi 31%

ORTHO
500 vs CYBERSHOKE -> CYBERSHOKE 6%
fnatic vs betboom -> fnatic 17%
ARCRED vs sangal -> sangal 38%
vitality vs liquid -> vitality 28%
ShindeN vs Yawara -> ShindeN 38%
oddik vs sharks -> sharks 6%
Passion UA vs Ninjas in Pyjamas -> Passion UA 36%
CYBERSHOKE vs Sangal -> Sangal 23%
hotu vs 9ine -> 9ine 17%
big vs betclic -> big 36%
hotu vs ruby -> hotu 24%
spirit vs virtus.pro -> spirit 34%
Partizan vs Sashi -> Sashi 22%

"""


# Try 1 layer instead of 2 layers
# try less neurons for example 16
# Weight decay from 0.01 to 0.05 or 0.1 is a good idea not oferfiting
# Short traning is a good idea stop when accuracy 100%

"""
FIXED CODE INSTEAD OF ALL INPUTS IN ONE - IM USING 2 Teams seperate
"""

# LARGE DATA SET AND SMALL BATCH to avoid overfiting.

"""
Change layers only inside model not here
"""

# TRY GROKKING SOME DAY SPEED UP DATA SYSTEM
# TRY GROKKING SOME DAY SPEED UP DATA SYSTEM
# TRY GROKKING SOME DAY SPEED UP DATA SYSTEM

# instead of (std) try (ratio)
CRITERION = "mse"  # mse or entropy
COMPLEX_TYPE = "std"  # std or complex or x2 or ratio or diffrence or gated USE (std or gated2) normed or mix or ortho
NN_TYPE = "liquid"  # liquid or attention

# 15:44
NEURONS = 32
LAYERS = 1 ### if you wanna change layers change in in the model not here not LAYERS parameter !!!
EPOCHS = 2_50  0############1000#500
DROPOUT =  0  # 0.1
ACCURACY_STOP_AT_COUNT = 99995  ######5
WEIGHT_DECAY = 0.01

# Stop at avarage 90% accuracy on all data
# Stop at avarage 90% accuracy on all data Its avoid overfiting
# Stop at avarage 90% accuracy on all data


"""
Weight Decay
| Matches   | Suggested `weight_decay` | Notes                                     |
| --------- | ------------------------ | ----------------------------------------- |
| **≤ 300** | **0.05–0.10**            | Strong regularization (you’re doing now). |
| **\~1k**  | **0.02–0.05**            | Still small; keep it firm.                |
| **1–2k**  | **0.01–0.03**            | Moderate regularization.                  |
| **3–5k**  | **0.005–0.02**           | You can relax it.                         |
| **>10k**  | **0.001–0.01**           | Light regularization usually enough.      |
"""

"""
| Dataset Size     | Neurons (Hidden Dim)                |
| ---------------- | ----------------------------------- |
| < 1000 games     | `16` or `32`                        |
| 1000–3000 games  | `32` or `64`                        |
| 3000–5000+ games | `64` or `128` (with regularization) |

"""


def parse_score_from_result(result_str):
    match = re.search(r"(\d+):(\d+)", result_str)
    if not match:
        raise ValueError(f"❌ Invalid result format: '{result_str}'")
    return int(match.group(1)), int(match.group(2))


def extract_team_stats_LAST(team_name, df):
    team_players = df[df["Team"] == team_name]
    return [
        {
            "player": row["Player"],
            "K": int(row["K"]),
            "D": int(row["D"])
        }
        for _, row in team_players.iterrows()
    ]


def parse_form(value):
    try:
        value_str = str(value).strip()
        if value_str.endswith('%'):
            sign = -1 if '-' in value_str else 1
            number = int(value_str.replace('%', '').replace('+', '').replace('-', ''))
            return sign * number
        else:
            return int(value_str)  # fallback if it's already a number string
    except Exception:
        return None  # or 0 or some default fallback


def extract_team_stats(team_name, df):
    team_players = df[df["Team"] == team_name]
    return [
        {
            "player": row["Player"],
            "K": int(row["K"]),
            "D": int(row["D"]),
            "A": int(row["A"]),
            "+/-": int(row["+/-"]),
            "ADR": int(row["ADR"]),
            "MAP_SCORE": float(row["MAP SCORE"]),
            "SCORE": float(row["SCORE"]),
            "FORM": parse_form(row["FORM"])
        }
        for _, row in team_players.iterrows()
    ]


def get_team_score(team, df):
    result_str = str(df[df["Team"] == team].iloc[0]["Result"]).strip()
    return parse_score_from_result(result_str)  # returns (team_score, opponent_score)


# === Configuration ===
base_path = "CSGO_DATA_MATCHES/matches/"
team1 = "MOUZ"  # Set your team name here

# === Load and Combine All CSVs ===
all_dataframes = []
match_counter = 0

for folder_id in range(1, 99999):
    folder_path = os.path.join(base_path, str(folder_id))
    csv_files = glob.glob(os.path.join(folder_path, "*.csv"))
    if not csv_files:
        break
    for csv_file in csv_files:
        df = pd.read_csv(csv_file, encoding='utf-8')
        match_counter += 1
        df["Index"] = match_counter  # Unique match ID
        all_dataframes.append(df)

if not all_dataframes:
    raise RuntimeError("No match data found!")

combined_df = pd.concat(all_dataframes, ignore_index=False)

# === Parse datetime and sort ===
datetime_col = combined_df.columns[0]
combined_df[datetime_col] = pd.to_datetime(combined_df[datetime_col])
combined_df = combined_df.sort_values(by=[datetime_col, "Index"]).reset_index(drop=True)

infrence_df_copy = combined_df.copy()

print(combined_df.tail(10))
# WolFÃ½
# WolFÃ½
# WolFÃ½
# Get unique team names
unique_players = combined_df["Player"].unique()
#############################print(unique_players)

# Create team-to-index mapping
player_to_idx = {player: idx + 1 for idx, player in enumerate(unique_players)}

# Create index-to-team mapping
idx_to_player = {idx: player for player, idx in player_to_idx.items()}

# (Optional) Print mappings
# print("Team to Index Mapping:")
# print(player_to_idx)
# xertioN
# print("\nIndex to Team Mapping:")
# print(idx_to_player)

import os
import json
import random
import torch


def generate_discrete_embedding(embed_size=15, value_pool=None):
    if value_pool is None:
        value_pool = [round(i * 0.1, 1) for i in range(1, 11)]  # 0.1 to 1.0
    return [random.choice(value_pool) for _ in range(embed_size)]


def is_valid_embedding(candidate, existing_embeddings, min_diff_slots=3):
    for emb in existing_embeddings:
        # Count how many slots are different
        diffs = sum(c != e for c, e in zip(candidate, emb))
        if diffs < min_diff_slots:
            return False
    return True


def generate_and_save_unique_player_embeddings(player_to_idx, embed_size=15,
                                               save_path="CSGO_DATA/player_embeddings.json"):
    if os.path.exists(save_path):
        with open(save_path, "r") as f:
            saved_embeddings = json.load(f)
    else:
        saved_embeddings = {}

    existing_embeddings = list(saved_embeddings.values())
    updated = False
    value_pool = [round(i * 0.1, 1) for i in range(1, 11)]  # [0.1, 0.2, ..., 1.0]

    for player in player_to_idx:
        if player not in saved_embeddings:
            # Try until a valid embedding is found
            max_attempts = 10_000
            for _ in range(max_attempts):
                candidate = generate_discrete_embedding(embed_size, value_pool)
                if is_valid_embedding(candidate, existing_embeddings):
                    saved_embeddings[player] = candidate
                    existing_embeddings.append(candidate)
                    updated = True
                    break
            else:
                raise ValueError(
                    f"❌ Could not generate valid embedding for player '{player}' after {max_attempts} tries.")

    if updated:
        with open(save_path, "w") as f:
            json.dump(saved_embeddings, f, indent=2)
        print(f"✅ New unique embeddings added and saved to: {save_path}")
    else:
        print("✅ All player embeddings already exist.")

    # Convert to tensor dictionary for actual use
    tensor_embeddings = {player: torch.tensor(embed) for player, embed in saved_embeddings.items()}
    return tensor_embeddings


import torch
import json
import os


def generate_and_save_player_embeddings(player_to_idx, embed_size=15, save_path="CSGO_DATA/player_embeddings.json"):
    if os.path.exists(save_path):
        with open(save_path, "r") as f:
            saved_embeddings = json.load(f)
    else:
        saved_embeddings = {}

    updated = False
    for player, idx in player_to_idx.items():
        if player not in saved_embeddings:
            random_embed = torch.randn(embed_size).tolist()  # Random vector
            saved_embeddings[player] = random_embed
            updated = True

    if updated:
        with open(save_path, "w") as f:
            json.dump(saved_embeddings, f, indent=2)
        print(f"✅ New embeddings added and saved to: {save_path}")
    else:
        print("✅ All player embeddings already exist.")

    # Convert to tensor dictionary for actual use
    tensor_embeddings = {player: torch.tensor(embed) for player, embed in saved_embeddings.items()}
    return tensor_embeddings


# OLD LAST RANDOM EMBEDINGS
#################player_embeddings = generate_and_save_player_embeddings(player_to_idx)
# Below bar code embeds
player_embeddings = generate_and_save_unique_player_embeddings(player_to_idx)

# Remove any rows where FORM is null or has unexpected characters
clean_form = combined_df['FORM'].dropna().astype(str)
# Keep only values that look like percentages (e.g., "+5%", "-3%", "0%")
valid_form = clean_form[clean_form.str.match(r"^[+-]?\d+%$")]
# Convert valid entries to float
combined_df.loc[valid_form.index, 'FORM_numeric'] = valid_form.str.rstrip('%').astype(float)
# Now compute max and min safely
max_form = combined_df['FORM_numeric'].max()
min_form = combined_df['FORM_numeric'].min()
print(f"Max FORM: {max_form}%")
print(f"Min FORM: {min_form}%")

max_k = combined_df['K'].max()
min_k = combined_df['K'].min()
max_d = combined_df['D'].max()
min_d = combined_df['D'].min()
max_a = combined_df['A'].max()
min_a = combined_df['A'].min()
max_plus_minus = combined_df['+/-'].max()
min_plus_minus = combined_df['+/-'].min()
max_adr = combined_df['ADR'].max()
min_adr = combined_df['ADR'].min()
max_map_score = combined_df['MAP SCORE'].max()
min_map_score = combined_df['MAP SCORE'].min()
max_score = combined_df['SCORE'].max()
min_score = combined_df['SCORE'].min()


class MinMaxScaler_LAST:
    def __init__(self, min_val, max_val):
        if max_val == min_val:
            raise ValueError("max_val and min_val must be different")
        self.min_val = min_val
        self.max_val = max_val

    def scale(self, x):
        return (x - self.min_val) / (self.max_val - self.min_val)

    def inverse_scale(self, scaled_x):
        return scaled_x * (self.max_val - self.min_val) + self.min_val


class MinMaxScaler:
    def __init__(self, min_val, max_val):
        self.min = min_val
        self.max = max_val

    def __call__(self, value):
        return (value - self.min) / (self.max - self.min + 1e-8)  # to avoid div by zero


scalar_K = MinMaxScaler(min_k, max_k)
scalar_D = MinMaxScaler(min_d, max_d)
scalar_A = MinMaxScaler(min_a, max_a)
scalar_plus_minus = MinMaxScaler(min_plus_minus, max_plus_minus)
scalar_ADR = MinMaxScaler(min_adr, max_adr)
scalar_map_score = MinMaxScaler(min_map_score, max_map_score)
scalar_score = MinMaxScaler(min_score, max_score)
scalar_Form = MinMaxScaler(min_form, max_form)

########################################################################
# combined_df = combined_df.iloc[:-50]
########################################################################

# === Get Latest Match Info ===
#######latest_datetime = combined_df[datetime_col].max()
#######latest_match_df = combined_df[combined_df[datetime_col] == latest_datetime]
folder_counter = 1
while True:
    if CREATE_DATA == False: break

    folder_path = f'CSGO_DATA/fixed_data/{folder_counter}'

    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
        print(f"✅ Created new folder: {folder_path}")
        # Ready to use this folder
    # else:
    #    file_count = sum(
    #        1 for entry in os.listdir(folder_path)
    #        if os.path.isfile(os.path.join(folder_path, entry))
    #    )
    #    if file_count == 0:
    #        print(f"✅ Using existing empty folder: {folder_path}")
    #        pass  # This folder is empty and ready to use
    #    else:
    #        folder_counter += 1  # Try next folder

    else:
        file_count = sum(
            1 for entry in os.listdir(folder_path)
            if os.path.isfile(os.path.join(folder_path, entry))
        )

        if file_count == 0:
            print(f"✅ Using existing empty folder: {folder_path}, !{folder_counter}!")
        else:
            folder_counter += 1
            continue  # 🔧 Go to next iteration with updated counter

    time.sleep(WAIT_TIME)
    print(f"DATA_LEN-> {len(combined_df)}")
    if len(combined_df) == 0:
        print("ALL_DATA_DONE!!!!!!!!!!!!!!!!!")
        break
    # === Get Latest Match Info by Index, not datetime ===
    latest_index = combined_df["Index"].max()
    latest_match_df = combined_df[combined_df["Index"] == latest_index]

    # print(combined_df.tail(50))
    # print("---------------------------------------------")
    # print(combined_df.head(20))

    team_names = latest_match_df["Team"].drop_duplicates().tolist()
    if len(team_names) != 2:
        raise ValueError("❌ Expected exactly 2 teams in the match")

    team1_name, team2_name = team_names  # purely “row-order”; no special meaning

    result_str = latest_match_df[latest_match_df["Team"] == team1_name]["Result"].iloc[0]
    if team1_name in result_str:
        winner = 0
    else:
        winner = 1

    # Prepare the match summary
    match_datetime = latest_match_df[datetime_col].iloc[0]

    match_summary_mainsy = {
        "team1": team1_name,
        "team2": team2_name,
        "score": f"{result_str}",
        "winner": winner,
        "datetime": match_datetime.strftime("%Y-%m-%d %H:%M:%S"),
        "team1_players": extract_team_stats(team1_name, latest_match_df),
        "team2_players": extract_team_stats(team2_name, latest_match_df)
    }

    # === Save to JSON ===
    # output_path = "CSGO_DATA/latest_match_summary.json"
    # output_path= f"CSGO_DATA/fixed_data/{folder_counter}/mains.json"
    # with open(output_path, "w") as f:
    #    json.dump(match_summary, f, indent=4)
    # print(f"Saved latest match summary to {output_path}")

    combined_df = combined_df[combined_df["Index"] != latest_index]
    print(f"Removed match with Index {latest_index} from combined_df")

    team1_match_indices = (
        combined_df[combined_df["Team"] == team1_name]["Index"]
        .drop_duplicates()
        .sort_values(ascending=False)
        .reset_index(drop=True)
    )

    total_available = len(team1_match_indices)
    print(f"Found {total_available} match(es) for {team1_name}. Requested: {history_amount}")

    if total_available < history_amount:
        print("No enough matches....")
        continue

    if total_available == 0:
        print(f"❌ No matches found for team: {team1_name}")
    else:
        all_jsons_1 = []
        for i, match_index in enumerate(team1_match_indices[:history_amount]):
            match_df = combined_df[combined_df["Index"] == match_index]
            match_teams = match_df["Team"].drop_duplicates().tolist()

            match_date = match_df[datetime_col].iloc[0]
            print(f"Match {i + 1}: Index={match_index}, Date={match_date}")

            if len(match_teams) != 2:
                print(f"❌ Match {i + 1} has unexpected team count: {match_teams}")
                continue

            t1, t2 = match_teams

            ######################result_str = latest_match_df[latest_match_df["Team"] == team1_name]["Result"].iloc[0]
            result_str = match_df[match_df["Team"] == t1]["Result"].iloc[0]
            if t1 in result_str:
                winner = 0
            else:
                winner = 1

            match_datetime = match_df[datetime_col].iloc[0]

            match_summary_t1 = {
                "team1": t1,
                "team2": t2,
                "score": f"{result_str}",
                "winner": winner,
                "datetime": match_datetime.strftime("%Y-%m-%d %H:%M:%S"),
                "team1_players": extract_team_stats(t1, match_df),
                "team2_players": extract_team_stats(t2, match_df)
            }

            all_jsons_1.append(match_summary_t1)
            # output_path_team1 = f"CSGO_DATA/{team1_name}_match_{i + 1}_summary.json"
            # output_path_team1= f"CSGO_DATA/fixed_data/{folder_counter}/T1_DATA_{i + 1}.json"
            # with open(output_path_team1, "w") as f:
            #    json.dump(match_summary, f, indent=4)
            # print(f"✅ Saved match {i + 1} summary of {team1_name} to {output_path_team1}")

    team2_match_indices = (
        combined_df[combined_df["Team"] == team2_name]["Index"]
        .drop_duplicates()
        .sort_values(ascending=False)
        .reset_index(drop=True)
    )

    total_available = len(team2_match_indices)
    print(f"Found {total_available} match(es) for {team2_name}. Requested: {history_amount}")

    if total_available < history_amount:
        print("No enough matches....")
        continue

    if total_available == 0:
        print(f"❌ No matches found for team: {team2_name}")

    else:
        all_jsons_2 = []
        for i, match_index in enumerate(team2_match_indices[:history_amount]):
            match_df = combined_df[combined_df["Index"] == match_index]
            match_teams = match_df["Team"].drop_duplicates().tolist()

            match_date = match_df[datetime_col].iloc[0]
            print(f"Match {i + 1}: Index={match_index}, Date={match_date}")

            if len(match_teams) != 2:
                print(f"❌ Match {i + 1} has unexpected team count: {match_teams}")
                continue

            t1, t2 = match_teams

            #########################result_str = latest_match_df[latest_match_df["Team"] == team2_name]["Result"].iloc[0]
            result_str = match_df[match_df["Team"] == t1]["Result"].iloc[0]
            if t1 in result_str:
                winner = 0
            else:
                winner = 1

            match_datetime = match_df[datetime_col].iloc[0]

            match_summary_t2 = {
                "team1": t1,
                "team2": t2,
                "score": f"{result_str}",
                "winner": winner,
                "datetime": match_datetime.strftime("%Y-%m-%d %H:%M:%S"),
                "team1_players": extract_team_stats(t1, match_df),
                "team2_players": extract_team_stats(t2, match_df)
            }
            all_jsons_2.append(match_summary_t2)
            # output_path_team1 = f"CSGO_DATA/{team1_name}_match_{i + 1}_summary.json"
            # output_path_team1= f"CSGO_DATA/fixed_data/{folder_counter}/T1_DATA_{i + 1}.json"
            # with open(output_path_team1, "w") as f:
            #    json.dump(match_summary, f, indent=4)
            # print(f"✅ Saved match {i + 1} summary of {team1_name} to {output_path_team1}")

    #
    output_path = f"CSGO_DATA/fixed_data/{folder_counter}/mains.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(match_summary_mainsy, f, indent=4, ensure_ascii=False)
    print(f"Saved latest match summary to {output_path}")

    for x in range(len(all_jsons_1)):
        output_path_team1 = f"CSGO_DATA/fixed_data/{folder_counter}/T1_DATA_{x + 1}.json"
        with open(output_path_team1, "w", encoding="utf-8") as f:
            json.dump(all_jsons_1[x], f, indent=4, ensure_ascii=False)
        print(f"✅ Saved match {i + 1} summary of {team1_name} to {output_path_team1}")

    for x in range(len(all_jsons_2)):
        output_path_team2 = f"CSGO_DATA/fixed_data/{folder_counter}/T2_DATA_{x + 1}.json"
        with open(output_path_team2, "w", encoding="utf-8") as f:
            json.dump(all_jsons_2[x], f, indent=4, ensure_ascii=False)

        print(f"✅ Saved match {i + 1} summary of {team1_name} to {output_path_team2}")
#


if CREATE_DATA == True:
    time.sleep(999999999999999999999999999999999)


def load_json_with_detected_encoding(path):
    with open(path, "rb") as f:
        raw_data = f.read()
    detected = chardet.detect(raw_data)
    encoding = detected["encoding"] or "utf-8"
    try:
        return json.loads(raw_data.decode(encoding))
    except Exception as e:
        print(f"Failed to load {path} with encoding '{encoding}': {e}")
        raise


if CREATE_DATA_REVERS == True:

    base_path = "CSGO_DATA/fixed_data"
    folder_count = sum(
        1 for entry in os.listdir(base_path)
        if os.path.isdir(os.path.join(base_path, entry))
    )

    print(f"Total folders inside '{base_path}': {folder_count}")

    for x in range(folder_count):
        x += 1
        input_path = f"CSGO_DATA/fixed_data/{x}/mains.json"
        data = load_json_with_detected_encoding(input_path)

        # Reverse data logic
        reversed_data = {
            "team1": data["team2"],
            "team2": data["team1"],
            "score": data["score"],
            "winner": 0 if data["winner"] == 1 else 1,
            "datetime": data["datetime"],
            "team1_players": data["team2_players"],
            "team2_players": data["team1_players"]
        }

        folder_idx = folder_count + x
        output_folder = f'CSGO_DATA/fixed_data/{folder_idx}'
        os.makedirs(output_folder, exist_ok=True)

        output_path = f"{output_folder}/mains.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(reversed_data, f, indent=4, ensure_ascii=False)

        for xx in range(history_amount):
            xx += 1
            # Load T1 and save as T2
            input_path = f"CSGO_DATA/fixed_data/{x}/T1_DATA_{xx}.json"
            data = load_json_with_detected_encoding(input_path)
            output_path = f"CSGO_DATA/fixed_data/{folder_idx}/T2_DATA_{xx}.json"
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4, ensure_ascii=False)

            # Load T2 and save as T1
            input_path = f"CSGO_DATA/fixed_data/{x}/T2_DATA_{xx}.json"
            data = load_json_with_detected_encoding(input_path)
            output_path = f"CSGO_DATA/fixed_data/{folder_idx}/T1_DATA_{xx}.json"
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4, ensure_ascii=False)

        print(f"Loaded: {x}, Saved reversed data to: {folder_idx}")

        time.sleep(WAIT_TIME)

    time.sleep(9999999999999999999999999999)


def flatten_nested_input(input_list):
    flat = []
    for item in input_list:
        if isinstance(item, list):
            flat.extend(item)
        else:
            flat.append(item)
    return flat


import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


class SimpleAttentionNN(nn.Module):
    # def __init__(self, vocab, vocab_size, embedding_dim, hidden_dim, output_dim, max_players=10):
    def __init__(self, hidden_dim, output_dim):
        super(SimpleAttentionNN, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = 2
        assert hidden_dim % self.num_heads == 0, "hidden_dim must be divisible by num_heads"
        self.head_dim = hidden_dim // self.num_heads
        self.layers = LAYERS

        self.fc1 = nn.Linear(930, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)

        # Attention layers (query, key, value, norm)
        self.attention_blocks = nn.ModuleList()
        for _ in range(self.layers):
            block = nn.ModuleDict({
                'query': nn.Linear(hidden_dim, hidden_dim),
                'key': nn.Linear(hidden_dim, hidden_dim),
                'value': nn.Linear(hidden_dim, hidden_dim),
                'norm': nn.LayerNorm(hidden_dim)
            })
            self.attention_blocks.append(block)

        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.bn3 = nn.BatchNorm1d(hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, output_dim)

        base_path = "CSGO_DATA/fixed_data"
        folder_count = sum(
            1 for entry in os.listdir(base_path)
            if os.path.isdir(os.path.join(base_path, entry))
        )

        folder_count -= 1
        self.data_select = []
        self.data_amount = 0

        print(f"Total folders inside '{base_path}': {folder_count}")
        self.data_amount = folder_count
        for x in range(folder_count):
            self.data_select.append(x + 1)

    def multihead_attention(self, Q, K, V):
        B = Q.shape[0]

        def split_heads(x):
            return x.view(B, self.num_heads, self.head_dim)

        Q = split_heads(Q)
        K = split_heads(K)
        V = split_heads(V)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn_weights = F.softmax(scores, dim=-1)
        attn_output = torch.matmul(attn_weights, V)

        # Concatenate heads
        attn_output = attn_output.view(B, self.hidden_dim)
        return attn_output

    def forward(self):
        Y_LABELS = []
        all_batches = []

        for batch_idx in range(BATCH_SIZE):
            ###idx_random = random.randint(1, 28)
            idx_random = random.choice(self.data_select)
            self.data_select.remove(idx_random)
            if len(self.data_select) == 0:
                for x in range(self.data_amount):
                    self.data_select.append(x + 1)
            player_inputs = []

            for step in range((history_amount * 2) + 1):
                step_idx = step + 1  # for 1-based indexing

                # Load JSON file
                if step_idx == (history_amount * 2) + 1:
                    path = f"CSGO_DATA/fixed_data/{idx_random}/mains.json"
                    with open(path, "rb") as f:
                        raw_data = f.read()
                    encoding = chardet.detect(raw_data)["encoding"]
                    data = json.loads(raw_data.decode(encoding))
                    winner_label = data["winner"]
                    #############winner_tensor = torch.tensor([1.0, 0.0]) if winner_label == 0 else torch.tensor([0.0, 1.0])
                    winner_tensor = torch.tensor([1.0, 0.0], device=device) if winner_label == 0 else torch.tensor(
                        [0.0, 1.0], device=device)
                    Y_LABELS.append(winner_tensor)
                elif step_idx <= history_amount:
                    path = f"CSGO_DATA/fixed_data/{idx_random}/T1_DATA_{step_idx}.json"
                else:
                    t2_idx = step_idx - history_amount
                    path = f"CSGO_DATA/fixed_data/{idx_random}/T2_DATA_{t2_idx}.json"

                with open(path, "rb") as f:
                    raw_data = f.read()
                encoding = chardet.detect(raw_data)["encoding"]
                data = json.loads(raw_data.decode(encoding))

                if SHUFFLE_PLAYERS == True:
                    data_team1_player = data["team1_players"][:]
                    data_team2_player = data["team2_players"][:]
                    random.shuffle(data_team1_player)
                    random.shuffle(data_team2_player)
                    players = data_team1_player + data_team2_player
                else:
                    players = data["team1_players"] + data["team2_players"]
                match_winner = data["winner"]

                for player_data in players:
                    if step_idx == (history_amount * 2) + 1:
                        name = player_data["player"]
                    else:
                        name = player_data["player"]
                        K = player_data["K"]
                        D = player_data["D"]
                        A = player_data["A"]
                        plus_minus = player_data["+/-"]
                        ADR = player_data["ADR"]
                        MAP_SCORE = player_data["MAP_SCORE"]
                        SCORE = player_data["SCORE"]
                        FORM = player_data["FORM"]

                    # if name not in self.vocab:
                    #    raise ValueError(f"Unknown player name in data: {name}")

                    embed = player_embeddings.get(name)
                    if embed is None:
                        raise ValueError(f"No embedding found for player: {name}")
                    embed = embed.tolist()

                    k_scaled = scalar_K(K)
                    d_scaled = scalar_D(D)
                    a_scaled = scalar_A(A)
                    plus_minus_scaled = scalar_plus_minus(plus_minus)
                    adr_scaled = scalar_ADR(ADR)
                    map_score_scaled = scalar_map_score(MAP_SCORE)
                    score_scaled = scalar_score(SCORE)
                    try:
                        form_scaled = scalar_Form(FORM)
                    except:
                        # print(f"form_scaled problem scaler: folder: {idx_random}")
                        # print(f"Form: {FORM}, Name: {name}")
                        form_scaled = 0

                    # Combine into single feature vector per player
                    if step_idx == (history_amount * 2) + 1:
                        player_vector = embed
                    else:
                        player_vector = embed + [k_scaled, d_scaled, a_scaled, plus_minus_scaled, adr_scaled,
                                                 map_score_scaled, score_scaled, form_scaled]
                    player_inputs.extend(player_vector)

                # Add match winner one-hot to the full match input
                if match_winner == 0:
                    player_inputs.extend([1.0, 0.0])
                else:
                    player_inputs.extend([0.0, 1.0])

            # Flattened match input → tensor (force float32 to avoid dtype mismatch)
            ###########player_inputs_tensor = torch.tensor(player_inputs, dtype=torch.float32).unsqueeze(0)  # [1, input_dim]
            player_inputs_tensor = torch.tensor(player_inputs, dtype=torch.float32).unsqueeze(0).to(device)
            all_batches.append(player_inputs_tensor)

        # Batch shape: [BATCH_SIZE, input_dim]
        batch_tensor = torch.cat(all_batches, dim=0)

        x = F.relu(self.bn1(self.fc1(batch_tensor)))
        x = F.relu(self.bn2(self.fc2(x)))

        # Multi-head attention blocks with residual connections
        for block in self.attention_blocks:
            Q = block['query'](x)
            K = block['key'](x)
            V = block['value'](x)
            attn_output = self.multihead_attention(Q, K, V)
            x = block['norm'](x + attn_output)

        # Final linear layers
        x = F.relu(self.bn3(self.fc3(x)))
        logits = self.fc4(x)

        return logits, Y_LABELS

    @torch.no_grad()
    def predict(self, TEAM1, TEAM2):
        self.eval()
        player_inputs = []

        for step in range((history_amount * 2) + 1):
            step_idx = step + 1  # for 1-based indexing

            if step_idx == (history_amount * 2) + 1:
                pass
            if step_idx <= history_amount:
                path = f"CSGO_DATA/infrence/T1_DATA_{step_idx}.json"
            else:
                t2_idx = step_idx - history_amount
                path = f"CSGO_DATA/infrence/T2_DATA_{t2_idx}.json"

            if step_idx != (history_amount * 2) + 1:
                with open(path, "rb") as f:
                    raw_data = f.read()
            encoding = chardet.detect(raw_data)["encoding"]
            data = json.loads(raw_data.decode(encoding))

            players = data["team1_players"] + data["team2_players"]
            match_winner = data["winner"]

            if step_idx == (history_amount * 2) + 1:
                for player_name in TEAM1:
                    name = f"{player_name}"
                    embed = player_embeddings.get(name)
                    player_vector = embed
                    player_inputs.extend(player_vector)
                for player_name in TEAM2:
                    name = f"{player_name}"
                    embed = player_embeddings.get(name)
                    player_vector = embed
                    player_inputs.extend(player_vector)
            else:
                for player_data in players:
                    name = player_data["player"]
                    K = player_data["K"]
                    D = player_data["D"]
                    A = player_data["A"]
                    plus_minus = player_data["+/-"]
                    ADR = player_data["ADR"]
                    MAP_SCORE = player_data["MAP_SCORE"]
                    SCORE = player_data["SCORE"]
                    FORM = player_data["FORM"]

                    # if name not in self.vocab:
                    #    raise ValueError(f"Unknown player name in data: {name}")

                    embed = player_embeddings.get(name)
                    if embed is None:
                        raise ValueError(f"No embedding found for player: {name}")
                    embed = embed.tolist()

                    k_scaled = scalar_K(K)
                    d_scaled = scalar_D(D)
                    a_scaled = scalar_A(A)
                    plus_minus_scaled = scalar_plus_minus(plus_minus)
                    adr_scaled = scalar_ADR(ADR)
                    map_score_scaled = scalar_map_score(MAP_SCORE)
                    score_scaled = scalar_score(SCORE)
                    form_scaled = scalar_Form(FORM)

                    player_vector = embed + [k_scaled, d_scaled, a_scaled, plus_minus_scaled, adr_scaled,
                                             map_score_scaled, score_scaled, form_scaled]
                    player_inputs.extend(player_vector)

            # Add match winner one-hot to the full match input
            if match_winner == 0:
                player_inputs.extend([1.0, 0.0])
            else:
                player_inputs.extend([0.0, 1.0])

        # Flattened match input → tensor (force float32 to avoid dtype mismatch)
        #####player_inputs_tensor = torch.tensor(player_inputs, dtype=torch.float32).unsqueeze(0)  # [1, input_dim]
        player_inputs_tensor = torch.tensor(player_inputs, dtype=torch.float32).unsqueeze(0).to(device)

        # Batch shape: [BATCH_SIZE, input_dim]
        batch_tensor = player_inputs_tensor

        x = F.relu(self.bn1(self.fc1(batch_tensor)))
        x = F.relu(self.bn2(self.fc2(x)))

        # Multi-head attention blocks with residual connections
        for block in self.attention_blocks:
            Q = block['query'](x)
            K = block['key'](x)
            V = block['value'](x)
            attn_output = self.multihead_attention(Q, K, V)
            x = block['norm'](x + attn_output)

        # Final linear layers
        x = F.relu(self.bn3(self.fc3(x)))
        logits = self.fc4(x)

        return logits


import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class TransformerBlock(nn.Module):
    def __init__(self, hidden_dim, num_heads):
        super(TransformerBlock, self).__init__()
        self.attention = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x):
        attn_output, _ = self.attention(x, x, x)
        x = self.norm1(x + self.dropout(attn_output))
        mlp_output = self.mlp(x)
        x = self.norm2(x + self.dropout(mlp_output))
        return x


class GPTStyleMatchModel(nn.Module):
    def __init__(self, input_dim=930, hidden_dim=128, output_dim=2, num_layers=4, num_heads=4):
        super(GPTStyleMatchModel, self).__init__()
        self.input_fc = nn.Linear(input_dim, hidden_dim)

        self.transformer_blocks = nn.Sequential(*[
            TransformerBlock(hidden_dim, num_heads)
            for _ in range(num_layers)
        ])

        self.output_fc = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, output_dim)
        )

        base_path = "CSGO_DATA/fixed_data"
        folder_count = sum(
            1 for entry in os.listdir(base_path)
            if os.path.isdir(os.path.join(base_path, entry))
        )

        folder_count -= 1
        self.data_select = []
        self.data_amount = 0

        print(f"Total folders inside '{base_path}': {folder_count}")
        self.data_amount = folder_count
        for x in range(folder_count):
            self.data_select.append(x + 1)

    def forward(self):
        Y_LABELS = []
        all_batches = []

        for batch_idx in range(BATCH_SIZE):
            ###idx_random = random.randint(1, 28)
            idx_random = random.choice(self.data_select)
            self.data_select.remove(idx_random)
            if len(self.data_select) == 0:
                for x in range(self.data_amount):
                    self.data_select.append(x + 1)
            player_inputs = []

            for step in range((history_amount * 2) + 1):
                step_idx = step + 1  # for 1-based indexing

                # Load JSON file
                if step_idx == (history_amount * 2) + 1:
                    path = f"CSGO_DATA/fixed_data/{idx_random}/mains.json"
                    with open(path, "rb") as f:
                        raw_data = f.read()
                    encoding = chardet.detect(raw_data)["encoding"]
                    data = json.loads(raw_data.decode(encoding))
                    winner_label = data["winner"]
                    #######################################winner_tensor = torch.tensor([1.0, 0.01], device=device) if winner_label == 0 else torch.tensor([0.01, 1.0], device=device)
                    winner_tensor = torch.tensor([0.9, 0.1], device=device) if winner_label == 0 else torch.tensor(
                        [0.1, 0.9], device=device)
                    Y_LABELS.append(winner_tensor)
                elif step_idx <= history_amount:
                    path = f"CSGO_DATA/fixed_data/{idx_random}/T1_DATA_{step_idx}.json"
                else:
                    t2_idx = step_idx - history_amount
                    path = f"CSGO_DATA/fixed_data/{idx_random}/T2_DATA_{t2_idx}.json"

                with open(path, "rb") as f:
                    raw_data = f.read()
                encoding = chardet.detect(raw_data)["encoding"]
                data = json.loads(raw_data.decode(encoding))

                if SHUFFLE_PLAYERS == True:
                    data_team1_player = data["team1_players"][:]
                    data_team2_player = data["team2_players"][:]
                    random.shuffle(data_team1_player)
                    random.shuffle(data_team2_player)
                    players = data_team1_player + data_team2_player
                else:
                    players = data["team1_players"] + data["team2_players"]
                match_winner = data["winner"]

                for player_data in players:
                    if step_idx == (history_amount * 2) + 1:
                        name = player_data["player"]
                    else:
                        name = player_data["player"]
                        K = player_data["K"]
                        D = player_data["D"]
                        A = player_data["A"]
                        plus_minus = player_data["+/-"]
                        ADR = player_data["ADR"]
                        MAP_SCORE = player_data["MAP_SCORE"]
                        SCORE = player_data["SCORE"]
                        FORM = player_data["FORM"]

                    # if name not in self.vocab:
                    #    raise ValueError(f"Unknown player name in data: {name}")

                    embed = player_embeddings.get(name)
                    if embed is None:
                        raise ValueError(f"No embedding found for player: {name}")
                    embed = embed.tolist()

                    k_scaled = scalar_K(K)
                    d_scaled = scalar_D(D)
                    a_scaled = scalar_A(A)
                    plus_minus_scaled = scalar_plus_minus(plus_minus)
                    adr_scaled = scalar_ADR(ADR)
                    map_score_scaled = scalar_map_score(MAP_SCORE)
                    score_scaled = scalar_score(SCORE)
                    try:
                        form_scaled = scalar_Form(FORM)
                    except:
                        # print(f"form_scaled problem scaler: folder: {idx_random}")
                        # print(f"Form: {FORM}, Name: {name}")
                        form_scaled = 0

                    # Combine into single feature vector per player
                    if step_idx == (history_amount * 2) + 1:
                        player_vector = embed
                    else:
                        # player_vector = embed + [k_scaled, d_scaled, a_scaled, plus_minus_scaled, adr_scaled, map_score_scaled, score_scaled, form_scaled]
                        player_vector = embed + [k_scaled, d_scaled, a_scaled, plus_minus_scaled, adr_scaled,
                                                 score_scaled, form_scaled]
                    player_inputs.extend(player_vector)

                # Add match winner one-hot to the full match input
                if match_winner == 0:
                    player_inputs.extend([1.0, 0.01])
                else:
                    player_inputs.extend([0.01, 1.0])

            # Flattened match input → tensor (force float32 to avoid dtype mismatch)
            ###########player_inputs_tensor = torch.tensor(player_inputs, dtype=torch.float32).unsqueeze(0)  # [1, input_dim]
            player_inputs_tensor = torch.tensor(player_inputs, dtype=torch.float32).unsqueeze(0).to(device)
            all_batches.append(player_inputs_tensor)

        # Batch shape: [BATCH_SIZE, input_dim]
        batch_tensor = torch.cat(all_batches, dim=0)

        x = self.input_fc(batch_tensor)  # shape: [batch_size, hidden_dim]
        x = x.unsqueeze(1)  # add sequence dim: [batch_size, seq_len=1, hidden_dim]

        x = self.transformer_blocks(x)  # [batch_size, 1, hidden_dim]
        x = x.squeeze(1)  # remove sequence dim

        out = self.output_fc(x)  # [batch_size, output_dim]
        return out, Y_LABELS

    @torch.no_grad()
    def predict(self, TEAM1, TEAM2):
        self.eval()

        player_inputs = []

        for step in range((history_amount * 2) + 1):
            step_idx = step + 1  # for 1-based indexing

            if step_idx == (history_amount * 2) + 1:
                pass
            elif step_idx <= history_amount:
                path = f"CSGO_DATA/infrence/T1_DATA_{step_idx}.json"
            else:
                t2_idx = step_idx - history_amount
                path = f"CSGO_DATA/infrence/T2_DATA_{t2_idx}.json"

            if step_idx != (history_amount * 2) + 1:
                with open(path, "rb") as f:
                    raw_data = f.read()
            encoding = chardet.detect(raw_data)["encoding"]
            data = json.loads(raw_data.decode(encoding))

            players = data["team1_players"] + data["team2_players"]
            match_winner = data["winner"]

            if step_idx == (history_amount * 2) + 1:
                for player_name in TEAM1:
                    name = f"{player_name}"
                    embed = player_embeddings.get(name)
                    player_vector = embed
                    player_inputs.extend(player_vector)
                for player_name in TEAM2:
                    name = f"{player_name}"
                    embed = player_embeddings.get(name)
                    player_vector = embed
                    player_inputs.extend(player_vector)
            else:
                for player_data in players:
                    name = player_data["player"]
                    K = player_data["K"]
                    D = player_data["D"]
                    A = player_data["A"]
                    plus_minus = player_data["+/-"]
                    ADR = player_data["ADR"]
                    MAP_SCORE = player_data["MAP_SCORE"]
                    SCORE = player_data["SCORE"]
                    FORM = player_data["FORM"]

                    # if name not in self.vocab:
                    #    raise ValueError(f"Unknown player name in data: {name}")

                    embed = player_embeddings.get(name)
                    if embed is None:
                        raise ValueError(f"No embedding found for player: {name}")
                    embed = embed.tolist()

                    k_scaled = scalar_K(K)
                    d_scaled = scalar_D(D)
                    a_scaled = scalar_A(A)
                    plus_minus_scaled = scalar_plus_minus(plus_minus)
                    adr_scaled = scalar_ADR(ADR)
                    map_score_scaled = scalar_map_score(MAP_SCORE)
                    score_scaled = scalar_score(SCORE)
                    form_scaled = scalar_Form(FORM)

                    # player_vector = embed + [k_scaled, d_scaled, a_scaled, plus_minus_scaled, adr_scaled, map_score_scaled, score_scaled, form_scaled]
                    player_vector = embed + [k_scaled, d_scaled, a_scaled, plus_minus_scaled, adr_scaled, score_scaled,
                                             form_scaled]
                    player_inputs.extend(player_vector)

            # Add match winner one-hot to the full match input
            if match_winner == 0:
                player_inputs.extend([1.0, 0.01])
            else:
                player_inputs.extend([0.01, 1.0])

        # Flattened match input → tensor (force float32 to avoid dtype mismatch)
        #####player_inputs_tensor = torch.tensor(player_inputs, dtype=torch.float32).unsqueeze(0)  # [1, input_dim]
        player_inputs_tensor = torch.tensor(player_inputs, dtype=torch.float32).unsqueeze(0).to(device)

        # Batch shape: [BATCH_SIZE, input_dim]
        batch_tensor = player_inputs_tensor

        # batch_tensor = torch.cat(all_batches, dim=0)

        x = self.input_fc(batch_tensor)  # shape: [batch_size, hidden_dim]
        x = x.unsqueeze(1)  # add sequence dim: [batch_size, seq_len=1, hidden_dim]

        x = self.transformer_blocks(x)  # [batch_size, 1, hidden_dim]
        x = x.squeeze(1)  # remove sequence dim

        out = self.output_fc(x)  # [batch_size, output_dim]
        return out


# NO TIME STEPS
class LiquidCell_ORG_LAST(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(LiquidCell, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

        self.input_weights = nn.Linear(input_size, hidden_size)
        self.hidden_weights = nn.Linear(hidden_size, hidden_size)

        # Time constants (tau), initialized in (0.1, 1.0)
        self.tau = nn.Parameter(torch.rand(hidden_size) * 0.9 + 0.1)

    def forward(self, x, h):
        # x: [batch_size, input_size]
        # h: [batch_size, hidden_size]
        new_h = torch.tanh(self.input_weights(x) + self.hidden_weights(h))
        h = h + (1.0 / self.tau) * (new_h - h)
        return h


THREADING_DATA = []


def worker(idx_random):
    global THREADING_DATA

    player_inputs1 = []
    player_inputs2 = []

    all_batches1 = []
    all_batches2 = []

    winner_tensor = []

    for step in range((history_amount * 2) + 1):
        step_idx = step + 1  # for 1-based indexing

        # Load JSON file
        if step_idx == (history_amount * 2) + 1:
            path = f"CSGO_DATA/fixed_data/{idx_random}/mains.json"
            with open(path, "rb") as f:
                raw_data = f.read()
            encoding = chardet.detect(raw_data)["encoding"]
            data = json.loads(raw_data.decode(encoding))
            winner_label = data["winner"]
            #######################################winner_tensor = torch.tensor([1.0, 0.01], device=device) if winner_label == 0 else torch.tensor([0.01, 1.0], device=device)
            if CRITERION == "mse":
                winner_tensor = torch.tensor([0.9, 0.1], device=device) if winner_label == 0 else torch.tensor(
                    [0.1, 0.9], device=device)
            if CRITERION == "entropy":
                winner_tensor = torch.tensor([1, 0], device=device) if winner_label == 0 else torch.tensor([0, 1],
                                                                                                           device=device)
        elif step_idx <= history_amount:
            path = f"CSGO_DATA/fixed_data/{idx_random}/T1_DATA_{step_idx}.json"
        else:
            t2_idx = step_idx - history_amount
            path = f"CSGO_DATA/fixed_data/{idx_random}/T2_DATA_{t2_idx}.json"

        with open(path, "rb") as f:
            raw_data = f.read()
        encoding = chardet.detect(raw_data)["encoding"]
        data = json.loads(raw_data.decode(encoding))

        if SHUFFLE_PLAYERS == "shuffle":
            data_team1_player = data["team1_players"][:]
            data_team2_player = data["team2_players"][:]
            random.shuffle(data_team1_player)
            random.shuffle(data_team2_player)
            players = data_team1_player + data_team2_player
        if SHUFFLE_PLAYERS == "static":
            players = data["team1_players"] + data["team2_players"]
        if SHUFFLE_PLAYERS == "sort":
            data_team1_player = sorted(data["team1_players"][:], key=lambda p: p["player"].lower())
            data_team2_player = sorted(data["team2_players"][:], key=lambda p: p["player"].lower())
            players = data_team1_player + data_team2_player
        match_winner = data["winner"]

        for player_data in players:
            if step_idx == (history_amount * 2) + 1:
                name = player_data["player"]
            else:
                name = player_data["player"]
                K = player_data["K"]
                D = player_data["D"]
                A = player_data["A"]
                plus_minus = player_data["+/-"]
                ADR = player_data["ADR"]
                MAP_SCORE = player_data["MAP_SCORE"]
                SCORE = player_data["SCORE"]
                FORM = player_data["FORM"]

            # if name not in self.vocab:
            #    raise ValueError(f"Unknown player name in data: {name}")
            name = name.encode("latin1").decode("utf-8")
            embed = player_embeddings.get(name)
            if embed is None:
                raise ValueError(f"No embedding found for player: {name}")
            embed = embed.tolist()

            k_scaled = scalar_K(K)
            d_scaled = scalar_D(D)
            a_scaled = scalar_A(A)
            plus_minus_scaled = scalar_plus_minus(plus_minus)
            adr_scaled = scalar_ADR(ADR)
            map_score_scaled = scalar_map_score(MAP_SCORE)
            score_scaled = scalar_score(SCORE)
            try:
                form_scaled = scalar_Form(FORM)
            except:
                # print(f"form_scaled problem scaler: folder: {idx_random}")
                # print(f"Form: {FORM}, Name: {name}")
                form_scaled = 0

            # Combine into single feature vector per player
            if step_idx == (history_amount * 2) + 1:
                player_vector = embed
            else:
                # player_vector = embed + [k_scaled, d_scaled, a_scaled, plus_minus_scaled, adr_scaled, map_score_scaled, score_scaled, form_scaled]
                player_vector = embed + [k_scaled, d_scaled, a_scaled, plus_minus_scaled, adr_scaled, score_scaled,
                                         form_scaled]

            if step_idx == (history_amount * 2) + 1:
                pass
            elif step_idx <= history_amount:
                player_inputs1.extend(player_vector)
            else:
                player_inputs2.extend(player_vector)

        # Add match winner one-hot to the full match input
        if step_idx == (history_amount * 2) + 1:
            pass
        elif step_idx <= history_amount:
            if match_winner == 0:
                player_inputs1.extend([1.0, 0.01])
            else:
                player_inputs1.extend([0.01, 1.0])
        else:
            if match_winner == 0:
                player_inputs2.extend([1.0, 0.01])
            else:
                player_inputs2.extend([0.01, 1.0])

    # Flattened match input → tensor (force float32 to avoid dtype mismatch)
    ###########player_inputs_tensor = torch.tensor(player_inputs, dtype=torch.float32).unsqueeze(0)  # [1, input_dim]
    player_inputs_tensor1 = torch.tensor(player_inputs1, dtype=torch.float32).unsqueeze(0).to(device)
    all_batches1.append(player_inputs_tensor1)
    player_inputs_tensor2 = torch.tensor(player_inputs2, dtype=torch.float32).unsqueeze(0).to(device)
    all_batches2.append(player_inputs_tensor2)

    THREADING_DATA.append([all_batches1, all_batches2, winner_tensor])


# TIME STEPS
class LiquidCell(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(LiquidCell, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

        self.input_weights = nn.Linear(input_size, hidden_size)
        self.hidden_weights = nn.Linear(hidden_size, hidden_size)

        # Time constants (tau), initialized in (0.1, 1.0)
        self.tau = nn.Parameter(torch.rand(hidden_size) * 0.9 + 0.1)

    def _step(self, x_t, h):
        # x_t: [batch, input_size], h: [batch, hidden]
        new_h = torch.tanh(self.input_weights(x_t) + self.hidden_weights(h))
        # reshape tau to broadcast across batch dimension
        tau = self.tau.view(1, -1)
        h = h + (1.0 / tau) * (new_h - h)
        return h

    def forward(self, x, h):
        """
        If x is 2-D:  x: [batch, input_size]   -> returns h_next
        If x is 3-D:  x: [batch, T, input_size] -> returns (outputs, h_final)
        """
        if x.dim() == 2:
            # Single time step (backward-compatible path)
            return self._step(x, h)

        if x.dim() == 3:
            batch_size, T, _ = x.size()
            outputs = []
            for t in range(T):
                h = self._step(x[:, t, :], h)
                outputs.append(h.unsqueeze(1))
            outputs = torch.cat(outputs, dim=1)  # [batch, T, hidden]
            return outputs, h

        raise ValueError(f"Expected x to be 2-D or 3-D, got shape {tuple(x.size())}")


class LiquidNN(nn.Module):
    def __init__(self, input_dim=930, hidden_dim=128, output_dim=2, num_layers=2):
        super(LiquidNN, self).__init__()
        self.input_fc = nn.Linear(input_dim, hidden_dim)

        self.liquid1 = LiquidCell(hidden_dim, hidden_dim)
        self.liquid2 = LiquidCell(hidden_dim, hidden_dim)

        self.transformer_blocks = nn.Sequential(*[
            TransformerBlock(hidden_dim, 2)
            for _ in range(num_layers)
        ])

        if COMPLEX_TYPE == "std" or COMPLEX_TYPE == "gated" or COMPLEX_TYPE == "gated2":
            self.output_fc = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, output_dim)
            )
        if COMPLEX_TYPE == "normed" or COMPLEX_TYPE == "mix" or COMPLEX_TYPE == "ortho":
            self.output_fc = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, output_dim)
            )
        if COMPLEX_TYPE == "complex":
            self.output_fc = nn.Sequential(
                nn.LayerNorm(4 * hidden_dim),
                nn.Linear(4 * hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 2)
            )
        if COMPLEX_TYPE == "x2":
            self.output_fc = nn.Sequential(
                nn.LayerNorm(2 * hidden_dim),
                nn.Linear(2 * hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 2)
            )
        if COMPLEX_TYPE == "ratio":
            self.output_fc = nn.Sequential(
                nn.LayerNorm(2 * hidden_dim),
                nn.Linear(2 * hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 2)
            )
        if COMPLEX_TYPE == "diffrence":
            self.output_fc = nn.Sequential(
                nn.LayerNorm(2 * hidden_dim),
                nn.Linear(2 * hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 2)
            )

        base_path = "CSGO_DATA/fixed_data"
        folder_count = sum(
            1 for entry in os.listdir(base_path)
            if os.path.isdir(os.path.join(base_path, entry))
        )

        folder_count -= 1
        self.data_select = []
        self.data_amount = 0

        print(f"Total folders inside '{base_path}': {folder_count}")
        self.data_amount = folder_count
        for x in range(folder_count):
            self.data_select.append(x + 1)

    def run_liquid_layers(self, x):
        # x: [batch_size, hidden_dim]
        h1 = torch.zeros(x.size(0), self.liquid1.hidden_size).to(x.device)
        h2 = torch.zeros(x.size(0), self.liquid2.hidden_size).to(x.device)

        h1 = self.liquid1(x, h1)
        # h2 = self.liquid2(h1, h2)
        return h1

    def forward(self):
        global THREADING_DATA
        Y_LABELS = []
        all_batches1 = []
        all_batches2 = []

        threads = []

        THREADING_DATA = []

        for batch_idx in range(BATCH_SIZE):
            idx_random = random.choice(self.data_select)
            self.data_select.remove(idx_random)
            if len(self.data_select) == 0:
                for x in range(self.data_amount):
                    self.data_select.append(x + 1)
            t = threading.Thread(target=worker, args=(idx_random,))
            t.start()
            threads.append(t)

        for t in threads:
            t.join()

        for batch_idx in range(BATCH_SIZE):
            break
            ###idx_random = random.randint(1, 28)
            idx_random = random.choice(self.data_select)
            self.data_select.remove(idx_random)
            if len(self.data_select) == 0:
                for x in range(self.data_amount):
                    self.data_select.append(x + 1)

            player_inputs1 = []
            player_inputs2 = []

            for step in range((history_amount * 2) + 1):
                step_idx = step + 1  # for 1-based indexing

                # Load JSON file
                if step_idx == (history_amount * 2) + 1:
                    path = f"CSGO_DATA/fixed_data/{idx_random}/mains.json"
                    with open(path, "rb") as f:
                        raw_data = f.read()
                    encoding = chardet.detect(raw_data)["encoding"]
                    data = json.loads(raw_data.decode(encoding))
                    winner_label = data["winner"]
                    #######################################winner_tensor = torch.tensor([1.0, 0.01], device=device) if winner_label == 0 else torch.tensor([0.01, 1.0], device=device)
                    if CRITERION == "mse":
                        winner_tensor = torch.tensor([0.9, 0.1], device=device) if winner_label == 0 else torch.tensor(
                            [0.1, 0.9], device=device)
                    if CRITERION == "entropy":
                        winner_tensor = torch.tensor([1, 0], device=device) if winner_label == 0 else torch.tensor(
                            [0, 1], device=device)
                    Y_LABELS.append(winner_tensor)
                elif step_idx <= history_amount:
                    path = f"CSGO_DATA/fixed_data/{idx_random}/T1_DATA_{step_idx}.json"
                else:
                    t2_idx = step_idx - history_amount
                    path = f"CSGO_DATA/fixed_data/{idx_random}/T2_DATA_{t2_idx}.json"

                with open(path, "rb") as f:
                    raw_data = f.read()
                encoding = chardet.detect(raw_data)["encoding"]
                data = json.loads(raw_data.decode(encoding))

                if SHUFFLE_PLAYERS == "shuffle":
                    data_team1_player = data["team1_players"][:]
                    data_team2_player = data["team2_players"][:]
                    random.shuffle(data_team1_player)
                    random.shuffle(data_team2_player)
                    players = data_team1_player + data_team2_player
                if SHUFFLE_PLAYERS == "static":
                    players = data["team1_players"] + data["team2_players"]
                if SHUFFLE_PLAYERS == "sort":
                    data_team1_player = sorted(data["team1_players"][:], key=lambda p: p["player"].lower())
                    data_team2_player = sorted(data["team2_players"][:], key=lambda p: p["player"].lower())
                    players = data_team1_player + data_team2_player
                match_winner = data["winner"]

                for player_data in players:
                    if step_idx == (history_amount * 2) + 1:
                        name = player_data["player"]
                    else:
                        name = player_data["player"]
                        K = player_data["K"]
                        D = player_data["D"]
                        A = player_data["A"]
                        plus_minus = player_data["+/-"]
                        ADR = player_data["ADR"]
                        MAP_SCORE = player_data["MAP_SCORE"]
                        SCORE = player_data["SCORE"]
                        FORM = player_data["FORM"]

                    # if name not in self.vocab:
                    #    raise ValueError(f"Unknown player name in data: {name}")
                    name = name.encode("latin1").decode("utf-8")
                    embed = player_embeddings.get(name)
                    if embed is None:
                        raise ValueError(f"No embedding found for player: {name}")
                    embed = embed.tolist()

                    k_scaled = scalar_K(K)
                    d_scaled = scalar_D(D)
                    a_scaled = scalar_A(A)
                    plus_minus_scaled = scalar_plus_minus(plus_minus)
                    adr_scaled = scalar_ADR(ADR)
                    map_score_scaled = scalar_map_score(MAP_SCORE)
                    score_scaled = scalar_score(SCORE)
                    try:
                        form_scaled = scalar_Form(FORM)
                    except:
                        # print(f"form_scaled problem scaler: folder: {idx_random}")
                        # print(f"Form: {FORM}, Name: {name}")
                        form_scaled = 0

                    # Combine into single feature vector per player
                    if step_idx == (history_amount * 2) + 1:
                        player_vector = embed
                    else:
                        # player_vector = embed + [k_scaled, d_scaled, a_scaled, plus_minus_scaled, adr_scaled, map_score_scaled, score_scaled, form_scaled]
                        player_vector = embed + [k_scaled, d_scaled, a_scaled, plus_minus_scaled, adr_scaled,
                                                 score_scaled, form_scaled]

                    if step_idx == (history_amount * 2) + 1:
                        pass
                    elif step_idx <= history_amount:
                        player_inputs1.extend(player_vector)
                    else:
                        player_inputs2.extend(player_vector)

                # Add match winner one-hot to the full match input
                if step_idx == (history_amount * 2) + 1:
                    pass
                elif step_idx <= history_amount:
                    if match_winner == 0:
                        player_inputs1.extend([1.0, 0.01])
                    else:
                        player_inputs1.extend([0.01, 1.0])
                else:
                    if match_winner == 0:
                        player_inputs2.extend([1.0, 0.01])
                    else:
                        player_inputs2.extend([0.01, 1.0])

            # Flattened match input → tensor (force float32 to avoid dtype mismatch)
            ###########player_inputs_tensor = torch.tensor(player_inputs, dtype=torch.float32).unsqueeze(0)  # [1, input_dim]
            player_inputs_tensor1 = torch.tensor(player_inputs1, dtype=torch.float32).unsqueeze(0).to(device)
            all_batches1.append(player_inputs_tensor1)
            player_inputs_tensor2 = torch.tensor(player_inputs2, dtype=torch.float32).unsqueeze(0).to(device)
            all_batches2.append(player_inputs_tensor2)

        all_batches1 = []
        all_batches2 = []
        Y_LABELS = []
        for x in range(BATCH_SIZE):
            all_batches1.append(THREADING_DATA[x][0][0])
            all_batches2.append(THREADING_DATA[x][1][0])
            Y_LABELS.append(THREADING_DATA[x][2])

        # Batch shape: [BATCH_SIZE, input_dim]
        batch_tensor1 = torch.cat(all_batches1, dim=0)
        batch_tensor2 = torch.cat(all_batches2, dim=0)

        if NN_TYPE == "attention":
            x1 = self.input_fc(batch_tensor1)  # shape: [batch_size, hidden_dim]
            x1 = x1.unsqueeze(1)  # add sequence dim: [batch_size, seq_len=1, hidden_dim]

            x1 = self.transformer_blocks(x1)  # [batch_size, 1, hidden_dim]
            x1 = x1.squeeze(1)  # remove sequence dim

            x2 = self.input_fc(batch_tensor2)  # shape: [batch_size, hidden_dim]
            x2 = x2.unsqueeze(1)  # add sequence dim: [batch_size, seq_len=1, hidden_dim]

            x2 = self.transformer_blocks(x2)  # [batch_size, 1, hidden_dim]
            x2 = x2.squeeze(1)  # remove sequence dim

            if COMPLEX_TYPE == "std":
                diff = x1 - x2
            if COMPLEX_TYPE == "complex":
                diff = torch.cat([x1, x2, x1 - x2, x1 * x2], dim=-1)
            if COMPLEX_TYPE == "x2":
                diff = torch.cat([x1 - x2, x1 * x2], dim=-1)

        if NN_TYPE == "liquid":
            x1 = self.input_fc(batch_tensor1)
            x1 = self.run_liquid_layers(x1)

            x2 = self.input_fc(batch_tensor2)
            x2 = self.run_liquid_layers(x2)

            if COMPLEX_TYPE == "std":
                diff = x1 - x2
            if COMPLEX_TYPE == "complex":
                diff = torch.cat([x1, x2, x1 - x2, x1 * x2], dim=-1)
            if COMPLEX_TYPE == "x2":
                diff = torch.cat([x1 - x2, x1 * x2], dim=-1)
            if COMPLEX_TYPE == "ratio":
                diff = x1 - x2
                norm_diff = (x1 - x2) / (torch.abs(x1) + torch.abs(x2) + 1e-8)
                diff = torch.cat([diff, norm_diff], dim=-1)
            if COMPLEX_TYPE == "diffrence":
                diff = x1 - x2
                abs_diff = torch.abs(diff)
                diff = torch.cat([diff, abs_diff], dim=-1)
            if COMPLEX_TYPE == "gated":  # << NEW: simple, order-consistent, same dim as "std"
                anti = x1 - x2
                # symmetric scalars in (0,1]: gate ↑ when vectors align, ↓ when far apart
                cos = F.cosine_similarity(x1, x2, dim=-1, eps=1e-8).unsqueeze(1)  # [B,1]
                euc = torch.norm(anti, p=2, dim=-1, keepdim=True)  # [B,1]
                gate = ((cos + 1.0) * 0.5) * (1.0 / (1.0 + euc))  # (0,1]
                diff = anti * gate
            if COMPLEX_TYPE == "gated2":  # << NEW: simple, order-consistent, same dim as "std"
                # """
                alpha = 0.5  # how much cosine matters
                beta = 1.0  # how much distance tempers
                cos = F.cosine_similarity(x1, x2, dim=-1, eps=1e-8).unsqueeze(1)  # in [-1,1]
                euc = torch.norm(x1 - x2, p=2, dim=-1, keepdim=True)
                den = torch.norm(x1, p=2, dim=-1, keepdim=True) + torch.norm(x2, p=2, dim=-1, keepdim=True) + 1e-8
                eucn = euc / den  # normalized distance in [0, ~1]
                gate = ((cos + 1.0) * 0.5).clamp(0, 1) ** alpha * (1.0 / (1.0 + beta * eucn))
                diff = (x1 - x2) * gate.clamp_min(1e-6)
                # """
            if COMPLEX_TYPE == "normed":
                eps = 1e-8
                denom = torch.norm(x1, p=2, dim=-1, keepdim=True) + torch.norm(x2, p=2, dim=-1, keepdim=True) + eps
                diff = (x1 - x2) / denom
            if COMPLEX_TYPE == "mix":
                cos = F.cosine_similarity(x1, x2, dim=-1, eps=1e-8).unsqueeze(1)  # symmetric in [-1,1]
                gate = ((cos + 1.0) * 0.5)  # [0,1]
                diff = ((x1 - x2) / (torch.norm(x1, 2, dim=-1, keepdim=True) + torch.norm(x2, 2, dim=-1,
                                                                                          keepdim=True) + 1e-8)) * gate.clamp_min(
                    1e-6)
            if COMPLEX_TYPE == "ortho":
                eps = 1e-8
                delta = x1 - x2
                s = x1 + x2  # symmetric
                s2 = (s * s).sum(dim=-1, keepdim=True) + eps
                proj = ((delta * s).sum(dim=-1, keepdim=True) / s2) * s
                diff = delta - proj
        out = self.output_fc(diff)

        return out, Y_LABELS

    @torch.no_grad()
    def predict(self, TEAM1, TEAM2):
        self.eval()

        player_inputs1 = []
        player_inputs2 = []

        for step in range((history_amount * 2) + 1):
            step_idx = step + 1  # for 1-based indexing

            if step_idx == (history_amount * 2) + 1:
                pass
            elif step_idx <= history_amount:
                path = f"CSGO_DATA/infrence/T1_DATA_{step_idx}.json"
            else:
                t2_idx = step_idx - history_amount
                path = f"CSGO_DATA/infrence/T2_DATA_{t2_idx}.json"

            if step_idx != (history_amount * 2) + 1:
                with open(path, "rb") as f:
                    raw_data = f.read()
            encoding = chardet.detect(raw_data)["encoding"]
            data = json.loads(raw_data.decode(encoding))

            players = data["team1_players"] + data["team2_players"]

            ##########################################################################
            ##########################################################################
            if SHUFFLE_PLAYERS == "shuffle_OFF":
                data_team1_player = data["team1_players"][:]
                data_team2_player = data["team2_players"][:]
                random.shuffle(data_team1_player)
                random.shuffle(data_team2_player)
                players = data_team1_player + data_team2_player
            if SHUFFLE_PLAYERS == "static_OFF":
                players = data["team1_players"] + data["team2_players"]
            ##########################################################################
            ##########################################################################
            if SHUFFLE_PLAYERS == "sort":
                data_team1_player = sorted(data["team1_players"][:], key=lambda p: p["player"].lower())
                data_team2_player = sorted(data["team2_players"][:], key=lambda p: p["player"].lower())
                players = data_team1_player + data_team2_player
                TEAM1 = sorted(TEAM1, key=lambda name: name.lower())
                TEAM2 = sorted(TEAM2, key=lambda name: name.lower())

            match_winner = data["winner"]

            if step_idx == (history_amount * 2) + 1:
                for player_name in TEAM1:
                    name = f"{player_name}"
                    embed = player_embeddings.get(name)
                    player_vector = embed
                    # player_inputs.extend(player_vector)
                for player_name in TEAM2:
                    name = f"{player_name}"
                    embed = player_embeddings.get(name)
                    player_vector = embed
                    # player_inputs.extend(player_vector)
            else:
                for player_data in players:
                    name = player_data["player"]
                    K = player_data["K"]
                    D = player_data["D"]
                    A = player_data["A"]
                    plus_minus = player_data["+/-"]
                    ADR = player_data["ADR"]
                    MAP_SCORE = player_data["MAP_SCORE"]
                    SCORE = player_data["SCORE"]
                    FORM = player_data["FORM"]

                    # if name not in self.vocab:
                    #    raise ValueError(f"Unknown player name in data: {name}")
                    name = name.encode("latin1").decode("utf-8")
                    embed = player_embeddings.get(name)
                    if embed is None:
                        raise ValueError(f"No embedding found for player: {name}")
                    embed = embed.tolist()

                    k_scaled = scalar_K(K)
                    d_scaled = scalar_D(D)
                    a_scaled = scalar_A(A)
                    plus_minus_scaled = scalar_plus_minus(plus_minus)
                    adr_scaled = scalar_ADR(ADR)
                    map_score_scaled = scalar_map_score(MAP_SCORE)
                    score_scaled = scalar_score(SCORE)
                    form_scaled = scalar_Form(FORM)

                    # player_vector = embed + [k_scaled, d_scaled, a_scaled, plus_minus_scaled, adr_scaled, map_score_scaled, score_scaled, form_scaled]
                    player_vector = embed + [k_scaled, d_scaled, a_scaled, plus_minus_scaled, adr_scaled, score_scaled,
                                             form_scaled]
                    if step_idx == (history_amount * 2) + 1:
                        pass
                    elif step_idx <= history_amount:
                        player_inputs1.extend(player_vector)
                    else:
                        player_inputs2.extend(player_vector)

            if step_idx == (history_amount * 2) + 1:
                pass
            elif step_idx <= history_amount:
                if match_winner == 0:
                    player_inputs1.extend([1.0, 0.01])
                else:
                    player_inputs1.extend([0.01, 1.0])
            else:
                if match_winner == 0:
                    player_inputs2.extend([1.0, 0.01])
                else:
                    player_inputs2.extend([0.01, 1.0])
            # Add match winner one-hot to the full match input

        # Flattened match input → tensor (force float32 to avoid dtype mismatch)
        #####player_inputs_tensor = torch.tensor(player_inputs, dtype=torch.float32).unsqueeze(0)  # [1, input_dim]

        input_tensor1 = torch.tensor(player_inputs1, dtype=torch.float32).unsqueeze(0).to(device)
        input_tensor2 = torch.tensor(player_inputs2, dtype=torch.float32).unsqueeze(0).to(device)

        if NN_TYPE == "attention":
            x1 = self.input_fc(input_tensor1)  # shape: [batch_size, hidden_dim]
            x1 = x1.unsqueeze(1)  # add sequence dim: [batch_size, seq_len=1, hidden_dim]

            x1 = self.transformer_blocks(x1)  # [batch_size, 1, hidden_dim]
            x1 = x1.squeeze(1)  # remove sequence dim

            x2 = self.input_fc(input_tensor2)  # shape: [batch_size, hidden_dim]
            x2 = x2.unsqueeze(1)  # add sequence dim: [batch_size, seq_len=1, hidden_dim]

            x2 = self.transformer_blocks(x2)  # [batch_size, 1, hidden_dim]
            x2 = x2.squeeze(1)  # remove sequence dim

            if COMPLEX_TYPE == "std":
                diff = x1 - x2
            if COMPLEX_TYPE == "complex":
                diff = torch.cat([x1, x2, x1 - x2, x1 * x2], dim=-1)
            if COMPLEX_TYPE == "x2":
                diff = torch.cat([x1 - x2, x1 * x2], dim=-1)

        if NN_TYPE == "liquid":
            x1 = self.input_fc(input_tensor1)
            x1 = self.run_liquid_layers(x1)

            x2 = self.input_fc(input_tensor2)
            x2 = self.run_liquid_layers(x2)

            if COMPLEX_TYPE == "std":
                diff = x1 - x2
            if COMPLEX_TYPE == "complex":
                diff = torch.cat([x1, x2, x1 - x2, x1 * x2], dim=-1)
            if COMPLEX_TYPE == "x2":
                diff = torch.cat([x1 - x2, x1 * x2], dim=-1)
            if COMPLEX_TYPE == "ratio":
                diff = x1 - x2
                norm_diff = (x1 - x2) / (torch.abs(x1) + torch.abs(x2) + 1e-8)
                diff = torch.cat([diff, norm_diff], dim=-1)
            if COMPLEX_TYPE == "diffrence":
                diff = x1 - x2
                abs_diff = torch.abs(diff)
                diff = torch.cat([diff, abs_diff], dim=-1)
            if COMPLEX_TYPE == "gated":  # << NEW: simple, order-consistent, same dim as "std"
                anti = x1 - x2
                # symmetric scalars in (0,1]: gate ↑ when vectors align, ↓ when far apart
                cos = F.cosine_similarity(x1, x2, dim=-1, eps=1e-8).unsqueeze(1)  # [B,1]
                euc = torch.norm(anti, p=2, dim=-1, keepdim=True)  # [B,1]
                gate = ((cos + 1.0) * 0.5) * (1.0 / (1.0 + euc))  # (0,1]
                diff = anti * gate
            if COMPLEX_TYPE == "gated2":  # << NEW: simple, order-consistent, same dim as "std"
                # """
                alpha = 0.5  # how much cosine matters
                beta = 1.0  # how much distance tempers
                cos = F.cosine_similarity(x1, x2, dim=-1, eps=1e-8).unsqueeze(1)  # in [-1,1]
                euc = torch.norm(x1 - x2, p=2, dim=-1, keepdim=True)
                den = torch.norm(x1, p=2, dim=-1, keepdim=True) + torch.norm(x2, p=2, dim=-1, keepdim=True) + 1e-8
                eucn = euc / den  # normalized distance in [0, ~1]
                gate = ((cos + 1.0) * 0.5).clamp(0, 1) ** alpha * (1.0 / (1.0 + beta * eucn))
                diff = (x1 - x2) * gate.clamp_min(1e-6)
                # """
            if COMPLEX_TYPE == "normed":
                eps = 1e-8
                denom = torch.norm(x1, p=2, dim=-1, keepdim=True) + torch.norm(x2, p=2, dim=-1, keepdim=True) + eps
                diff = (x1 - x2) / denom
            if COMPLEX_TYPE == "mix":
                cos = F.cosine_similarity(x1, x2, dim=-1, eps=1e-8).unsqueeze(1)  # symmetric in [-1,1]
                gate = ((cos + 1.0) * 0.5)  # [0,1]
                diff = ((x1 - x2) / (torch.norm(x1, 2, dim=-1, keepdim=True) + torch.norm(x2, 2, dim=-1,
                                                                                          keepdim=True) + 1e-8)) * gate.clamp_min(
                    1e-6)
            if COMPLEX_TYPE == "ortho":
                eps = 1e-8
                delta = x1 - x2
                s = x1 + x2  # symmetric
                s2 = (s * s).sum(dim=-1, keepdim=True) + eps
                proj = ((delta * s).sum(dim=-1, keepdim=True) / s2) * s
                diff = delta - proj

        out = self.output_fc(diff)
        return out


def save_model(model, optimizer, path="CSGO_DATA/model.pth"):
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }, path)
    print(f"Model saved to {path}")


def load_model(model, optimizer, path="CSGO_DATA/model.pth"):
    checkpoint = torch.load(path)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    model.eval()  # Set to eval mode by default
    print(f"Model loaded from {path}")
    return model, optimizer


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"📦 Using device: {device}")

# model = SimpleAttentionNN(vocab=player_to_idx, vocab_size=max(player_to_idx.values()) + 1, embedding_dim=EMBED, hidden_dim=NEURONS, output_dim=2, max_players=(history_amount * 20) + 10)
# model = SimpleAttentionNN(hidden_dim=NEURONS, output_dim=2).to(device)
###################model = GPTStyleMatchModel(input_dim=1040, hidden_dim=NEURONS, output_dim=2, num_layers=LAYERS, num_heads=4).to(device)
model = LiquidNN(input_dim=666, hidden_dim=NEURONS, output_dim=2, num_layers=LAYERS).to(device)  # 1484
optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=WEIGHT_DECAY)  # 0.025
##criterion = nn.CrossEntropyLoss()
if CRITERION == "entropy":
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
if CRITERION == "mse":
    criterion = nn.MSELoss()

ACCURACY_VALUES = []

acc_counter = 0
for epoch in range(EPOCHS):
    if LOAD_MODEL == True: break
    model.train()
    optimizer.zero_grad()

    output, Y = model()  # output: [BATCH_SIZE, 2], Y: list of one-hot tensors

    # Convert list of one-hot vectors to class indices
    ####targets = torch.stack(Y)  # shape: (BATCH_SIZE, 2)
    targets = torch.stack(Y).to(device)

    # For not MSE
    if CRITERION == "entropy":
        labels = torch.argmax(targets, dim=1)  # shape: (BATCH_SIZE,)
        loss = criterion(output, labels)
    # For not MSE

    if CRITERION == "mse":
        loss = criterion(output, targets)
    loss.backward()

    max_norm = 1.0  # You can tune this value
    nn_utils.clip_grad_norm_(model.parameters(), max_norm)

    optimizer.step()

    ###########print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {loss.item():.4f}")

    # ==== Accuracy Calculation ====
    # Predicted class: index of highest logit
    pred_classes = torch.argmax(output, dim=1)  # shape: (BATCH_SIZE,)
    true_classes = torch.argmax(targets, dim=1)  # shape: (BATCH_SIZE,)

    correct = (pred_classes == true_classes).sum().item()
    accuracy = correct / BATCH_SIZE * 100

    ACCURACY_VALUES.append(accuracy)
    if len(ACCURACY_VALUES) > TEST_AMOUNT:
        ACCURACY_VALUES.pop(0)

    average = sum(ACCURACY_VALUES) / len(ACCURACY_VALUES)
    if average >= AVG_ACC_TO_STOP_PROCENT:
        print(f"The avarage value is {AVG_ACC_TO_STOP_PROCENT} end of traning")
        print(ACCURACY_VALUES)
        print(len(ACCURACY_VALUES))
        break

    if accuracy == 100:
        acc_counter += 1
        if acc_counter == ACCURACY_STOP_AT_COUNT:
            print("Train stops accuracy limit.")
            break
    else:
        acc_counter = 0

    print(f"Epoch {epoch + 1}/{EPOCHS} - Loss: {loss.item():.4f} - Accuracy: {accuracy:.2f}%")
if LOAD_MODEL == False:
    save_model(model, optimizer)

if LOAD_MODEL == True:
    load_model(model, optimizer)


# Display 5 player nicknames from the latest match
def get_player_nicknames(team_name, match_df):
    team_players = match_df[match_df["Team"] == team_name]
    if "Player" in team_players.columns:
        return team_players["Player"].dropna().unique()[:5]
    else:
        return ["❓ 'Player' column not found."]


import os
import json
import torch.nn.functional as F

# Preprocess team name column once (add a lowercase version to avoid recomputing)
infrence_df_copy["Team_LC"] = infrence_df_copy["Team"].str.lower()

while True:
    team1_input = input("Team1: ").strip()
    team2_input = input("Team2: ").strip()

    team1_name = team1_input.lower()
    team2_name = team2_input.lower()

    if team1_name == team2_name:
        print("⚠️ Team names are the same. Please enter two different teams.")
        continue


    def get_recent_matches(team_lc_name):
        team_matches = infrence_df_copy[infrence_df_copy["Team_LC"] == team_lc_name]

        match_indices = (
            team_matches.drop_duplicates(subset=["Index"])
            .sort_values(by=datetime_col, ascending=False)["Index"]
            .reset_index(drop=True)
        )

        if len(match_indices) < history_amount:
            print(f"❌ Not enough matches found for team: {team_lc_name}")
            return None

        jsons = []
        for i, match_index in enumerate(match_indices[:history_amount]):
            match_df = infrence_df_copy[infrence_df_copy["Index"] == match_index]
            match_teams = match_df["Team"].drop_duplicates().tolist()

            if len(match_teams) != 2:
                print(f"❌ Match {i + 1} has invalid team count: {match_teams}")
                continue

            t1, t2 = match_teams
            match_datetime = match_df[datetime_col].iloc[0]

            result_df = match_df[match_df["Team_LC"] == team_lc_name]
            if result_df.empty:
                print(f"❌ Could not find result for team in match index {match_index}")
                continue

            result_str = result_df["Result"].iloc[0]
            winner = 0 if t1 in result_str else 1

            json_data = {
                "team1": t1,
                "team2": t2,
                "score": result_str,
                "winner": winner,
                "datetime": match_datetime.strftime("%Y-%m-%d %H:%M:%S"),
                "team1_players": extract_team_stats(t1, match_df),
                "team2_players": extract_team_stats(t2, match_df),
            }
            jsons.append(json_data)

        return jsons if len(jsons) == history_amount else None


    # Get recent matches
    team1_jsons = get_recent_matches(team1_name)
    team2_jsons = get_recent_matches(team2_name)

    if team1_jsons is None or team2_jsons is None:
        print("⚠️ Incomplete history data, skipping inference.")
        continue

    # Write inference data
    inference_path = f"CSGO_DATA/infrence"
    os.makedirs(inference_path, exist_ok=True)

    for i, match_json in enumerate(team1_jsons):
        path = os.path.join(inference_path, f"T1_DATA_{i + 1}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(match_json, f, indent=4, ensure_ascii=False)
        print(f"✅ Saved T1 match {i + 1} to {path}")

    for i, match_json in enumerate(team2_jsons):
        path = os.path.join(inference_path, f"T2_DATA_{i + 1}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(match_json, f, indent=4, ensure_ascii=False)
        print(f"✅ Saved T2 match {i + 1} to {path}")


    # Find official casing for team display
    def get_display_name(lc_name):
        row = infrence_df_copy[infrence_df_copy["Team_LC"] == lc_name]
        return row["Team"].iloc[0] if not row.empty else lc_name.upper()


    team1_display = get_display_name(team1_name)
    team2_display = get_display_name(team2_name)

    team1_players = get_player_nicknames(team1_display, infrence_df_copy)
    team2_players = get_player_nicknames(team2_display, infrence_df_copy)

    print(f"\n👥 {team1_display} Players: {', '.join(team1_players)}")
    print(f"👥 {team2_display} Players: {', '.join(team2_players)}\n")

    # Predict
    output = model.predict(team1_players, team2_players)
    probs = F.softmax(output, dim=1)[0]

    team1_prob = probs[0].item() * 100
    team2_prob = probs[1].item() * 100
    diff = abs(team1_prob - team2_prob)

    if team1_prob > team2_prob:
        print(f"🔮 Prediction: {team1_display} is more likely to win with {team1_prob:.2f}% chance.")
    else:
        print(f"🔮 Prediction: {team2_display} is more likely to win with {team2_prob:.2f}% chance.")

    print(f"📊 Difference in confidence: {diff:.2f}%")

    # Print number of games played by each team
    team1_total_matches = infrence_df_copy[infrence_df_copy["Team_LC"] == team1_name]["Index"].nunique()
    team2_total_matches = infrence_df_copy[infrence_df_copy["Team_LC"] == team2_name]["Index"].nunique()

    print(f"🗂️ {team1_display} has played {team1_total_matches} matches.")
    print(f"🗂️ {team2_display} has played {team2_total_matches} matches.\n")

































































