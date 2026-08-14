"""
Generate synthetic text-message + emoji pairs for emoji prediction from context.

Each emoji class has distinct vocabulary patterns, sentence structures, and sentiment.
Some messages are ambiguous (mixed signals) to make the task challenging.
"""
import numpy as np
import csv
import random
import os

random.seed(42)
np.random.seed(42)

EMOJI_CLASSES = {
    "😂": {
        "label": "laughing",
        "patterns": [
            "i can't even right now",
            "this is hilarious",
            "lmao stop",
            "that joke though",
            "literally dying",
            "rofl my whole life",
            "too funny i'm crying",
            "send help i can't breathe",
            "my sides hurt from laughing",
            "that meme is pure gold",
            "why is this so accurate",
            "i'm wheezing",
            "no way that just happened",
            "funniest thing all day",
            "can't stop laughing at this",
            "this killed me",
            "absolute comedy genius",
            "you're killing me smalls",
            "i'm in tears right now",
            "that punchline was unexpected",
        ],
        "filler": ["haha", "lol", "omg", "seriously", "dead", "funny", "joke", "comedy", "laugh", "hilarious", "crackup", "unstoppable"],
    },
    "❤️": {
        "label": "love",
        "patterns": [
            "you mean the world to me",
            "i love you so much",
            "my heart is full",
            "thinking of you always",
            "you make everything better",
            "forever and always",
            "can't imagine life without you",
            "you're my favorite person",
            "so grateful for you",
            "you light up my life",
            "together forever",
            "my soulmate",
            "you complete me",
            "every moment with you is precious",
            "you're my everything",
            "i adore you",
            "my heart belongs to you",
            "you're the best thing that happened",
            "sending all my love",
            "cherish every second with you",
        ],
        "filler": ["love", "heart", "miss", "hug", "kiss", "sweetheart", "darling", "baby", "dear", "forever", "always", "together"],
    },
    "😢": {
        "label": "sad",
        "patterns": [
            "i'm so heartbroken",
            "this really hurts",
            "feeling so down today",
            "nothing seems to go right",
            "i just want to cry",
            "missing you so much",
            "why does it have to be this way",
            "i can't take this anymore",
            "everything feels empty",
            "the world feels cold",
            "lost without you",
            "tears won't stop falling",
            "i feel so alone",
            "this is the worst",
            "my heart is shattered",
            "don't know how to go on",
            "it's been a rough day",
            "feeling broken inside",
            "so much pain right now",
            "wish things were different",
        ],
        "filler": ["sad", "cry", "hurt", "pain", "miss", "tears", "broken", "lost", "alone", "grief", "struggle", "dark"],
    },
    "🔥": {
        "label": "fire",
        "patterns": [
            "this is absolutely fire",
            "going crazy right now",
            "hype level off the charts",
            "that performance was insane",
            "straight killing it",
            "no one can touch this",
            "absolute beast mode",
            "unreal skills on display",
            "that drop was massive",
            "setting the stage on fire",
            "on another level",
            "can't be stopped",
            "dominating the competition",
            "pure talent right there",
            "that was legendary",
            "barraising the whole game",
            "so hyped for this",
            "crushing it as usual",
            "next level greatness",
            "bringing the heat today",
        ],
        "filler": ["fire", "hype", "lit", "insane", "crazy", "beast", "dope", "sick", "epic", "legendary", "unstoppable", "flex"],
    },
    "👍": {
        "label": "approval",
        "patterns": [
            "sounds good to me",
            "i agree with that",
            "nice work on this",
            "well done",
            "looks great",
            "that's a solid plan",
            "good job",
            "approved and moving forward",
            "exactly what i was thinking",
            "makes sense to me",
            "i'm on board with this",
            "solid contribution",
            "that's the right call",
            "good thinking",
            "smart approach",
            "that works for me",
            "let's go with that",
            "nice solution",
            "properly handled",
            "spot on assessment",
        ],
        "filler": ["good", "great", "nice", "agree", "approve", "solid", "work", "plan", "ok", "yes", "right", "correct"],
    },
    "😎": {
        "label": "cool",
        "patterns": [
            "staying cool under pressure",
            "that's how we do it",
            "effortless style",
            "smooth operator",
            "keeping it chill",
            "no sweat",
            "handling it like a boss",
            "that's the vibe",
            "too cool for school",
            "breezing through this",
            "calm and collected",
            "chill vibes only",
            "that swagger though",
            "owning the moment",
            "making it look easy",
            "confidence level maximum",
            "underrated flex",
            "low key amazing",
            "style on point",
            "classy move",
        ],
        "filler": ["cool", "chill", "smooth", "vibe", "boss", "style", "swagger", "flex", "chill", "easy", "fresh", "clean"],
    },
    "🎉": {
        "label": "celebration",
        "patterns": [
            "we did it team",
            "congratulations to everyone",
            "what an achievement",
            "time to celebrate",
            "mission accomplished",
            "so proud of this moment",
            "popping the champagne",
            "this calls for a party",
            "unbelievable milestone reached",
            "dream come true",
            "best news ever",
            "finally happened",
            "worth every bit of effort",
            "celebration time",
            "savoring this victory",
            "huge win for the team",
            "we made it happen",
            "outstanding result",
            "breaking out the good stuff",
            "this deserves a toast",
        ],
        "filler": ["celebrate", "win", "congrats", "party", "proud", "cheers", "happy", "success", "milestone", "achieve", "victory", "triumph"],
    },
    "😡": {
        "label": "angry",
        "patterns": [
            "this is absolutely unacceptable",
            "i'm furious about this",
            "how dare they do that",
            "enough is enough",
            "this makes my blood boil",
            "i've had it with this",
            "so frustrated right now",
            "can't believe this happened",
            "this is outrageous",
            "completely ridiculous",
            "not okay at all",
            "beyond disappointed",
            "someone needs to answer for this",
            "i'm done being quiet",
            "this crossed the line",
            "no excuse for this behavior",
            "absolutely livid",
            "fed up with this nonsense",
            "where's the accountability",
            "this is a joke and not the funny kind",
        ],
        "filler": ["angry", "mad", "furious", "unacceptable", "ridiculous", "hate", "worst", "terrible", "awful", "frustrated", "outrageous", "disgusted"],
    }
}


def generate_message(emoji, data, add_noise=True):
    """Generate a text message for a given emoji class."""
    base = random.choice(data["patterns"])

    # Sometimes add filler words
    if random.random() < 0.5:
        filler = random.choice(data["filler"])
        positions = ["start", "middle", "end"]
        pos = random.choice(positions)
        if pos == "start":
            base = f"{filler}! {base}"
        elif pos == "middle":
            words = base.split()
            if len(words) > 3:
                idx = random.randint(1, len(words) - 2)
                words.insert(idx, filler)
                base = " ".join(words)
        else:
            base = f"{base} {filler}"

    # Sometimes add emphasis
    if random.random() < 0.3:
        base = base.upper()
    elif random.random() < 0.4:
        words = base.split()
        idx = random.randint(0, len(words) - 1)
        words[idx] = words[idx] + "!"
        base = " ".join(words)

    return base


def main():
    n_per_class = 150  # ~1200 total
    messages = []
    msg_id = 1

    emojis = list(EMOJI_CLASSES.keys())

    for emoji, data in EMOJI_CLASSES.items():
        n = n_per_class + random.randint(-20, 20)  # asymmetric
        for _ in range(n):
            text = generate_message(emoji, data)
            messages.append({
                "msg_id": msg_id,
                "text": text,
                "emoji": emoji,
                "label": data["label"],
            })
            msg_id += 1

    # Add ambiguous/cross-over messages
    ambiguous = [
        ("that was so bad it's good", "😂"),
        ("love hurts sometimes", "😢"),
        ("angry but also impressed", "🔥"),
        ("happy tears right now", "😢"),
        ("cool with being uncool", "😎"),
        ("congrats on finally getting it right", "🎉"),
        ("approve of your rage", "😡"),
        ("laughing through the pain", "😂"),
        ("that hurt my feelings but also my ego", "😡"),
        ("celebrating small victories", "🎉"),
        ("good vibes only even when stressed", "😎"),
        ("hyped but also nervous", "🔥"),
        ("proud of you even though i'm mad", "😡"),
        ("crying happy tears", "😂"),
        ("that joke was so bad it circled back", "😂"),
    ]
    for text, emoji in ambiguous:
        label = EMOJI_CLASSES[emoji]["label"]
        messages.append({
            "msg_id": msg_id,
            "text": text,
            "emoji": emoji,
            "label": label,
        })
        msg_id += 1

    random.shuffle(messages)

    out_path = "/home/z/my-project/github-daily/work/emoji-text-predictor/data/emoji_messages.csv"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["msg_id", "text", "emoji", "label"])
        writer.writeheader()
        for m in messages:
            writer.writerow(m)

    print(f"Generated {len(messages)} text-emoji pairs")
    for emoji, data in EMOJI_CLASSES.items():
        cnt = sum(1 for m in messages if m["emoji"] == emoji)
        print(f"  {emoji} ({data['label']}): {cnt} messages")


if __name__ == "__main__":
    main()
