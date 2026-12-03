"""Builds the tool-calling training set for the Daymark agents: data/daymark/train.jsonl and val.jsonl.

Every example is one conversation as the model will see it when serving:

    system (the agent's compact prompt, tool_calling.build_system) -> user request ->
    assistant tool call -> tool result -> assistant answer           ("call" examples)
    system -> user greeting / thanks / general question -> assistant answer          ("none" and "qa")

Requests are generated from phrasing templates and slot vocabularies; the gold tool call for each is written
by the generator, so it is exactly what the request asks for. Guarantees, all checked by tests:

* every gold call is offered to that agent and passes Daymark's REAL schema (tool_calling.validate_args);
* train and validation use different phrasing templates, so val_loss measures phrasing it has not seen;
* nothing in the hand-written evaluation set (eval_cases.json) can appear in training: no identical request,
  and none of the topic words the evaluation uses;
* the output is deterministic for a given --seed.

Usage:  python build_tool_data.py [--seed 7] [--per-agent wins=40,tasks=70,...] [--none 40] [--qa 24]
"""
from __future__ import annotations

import argparse
import calendar
import json
import random
import string
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Callable

import tool_calling as tc

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "daymark"
QA_PATH = ROOT.parent / "lora-finetuning" / "data" / "distill_qa.jsonl"

DEFAULT_COUNTS = {"wins": 40, "wellness": 40, "notes": 45, "tasks": 70, "calendar": 30, "meals": 35}
MONTHS = [calendar.month_name[i] for i in range(1, 13)]
WEEKDAYS = list(calendar.day_name)

# Topic words of the hand-written evaluation cases. Training data may not use them, so the evaluation measures
# generalisation, not recall of a training example.
BANNED = ["statistics assignment", "visa interview", "5k", "scholarship", "thesis", "standup", "meeting minutes", "passport",
          "tuition", "login page", "safari", "jollof", "oats", "banana", "sleep matter", "journal entry"]

_FORMATTER = string.Formatter()


def fill(template: str, **slots) -> str:
    """Put the slots into a {placeholder} template."""
    return _FORMATTER.vformat(template, (), slots)


def at(w: str) -> str:
    """A date phrase as it follows a verb: 'tomorrow', 'on Friday', 'on March 3', 'in 4 days', 'next Monday'."""
    return w if w == "tomorrow" or w.startswith(("on ", "in ", "next ")) else f"on {w}"


def bare(w: str) -> str:
    """A date phrase without a leading 'on': 'due Friday', 'to March 3'."""
    return w[3:] if w.startswith("on ") else w


# --------------------------------------------------------------------------- dates


class Dates:
    def __init__(self, today: date):
        self.today = today

    def iso(self, d: date) -> str:
        return d.isoformat()

    def nice(self, d: date) -> str:
        return f"{MONTHS[d.month - 1][:3]} {d.day}"

    def phrase(self, rng: random.Random) -> tuple[str, date]:
        """(how a person writes an upcoming date, the date it means). A weekday means its nearest upcoming one."""
        t = self.today
        kind = rng.choice(["tomorrow", "weekday", "next_weekday", "month_day", "day_month", "in_days"])
        if kind == "tomorrow":
            return "tomorrow", t + timedelta(days=1)
        if kind == "in_days":
            n = rng.randint(2, 12)
            return f"in {n} days", t + timedelta(days=n)
        if kind in ("weekday", "next_weekday"):
            wd = rng.randrange(7)
            d = t + timedelta(days=(wd - t.weekday()) % 7 or 7)
            return (f"on {WEEKDAYS[wd]}" if kind == "weekday" else f"next {WEEKDAYS[wd]}"), d
        d = t + timedelta(days=rng.randint(3, 75))
        month = MONTHS[d.month - 1]
        return (f"{month} {d.day}" if kind == "month_day" else f"{d.day} {month}"), d

    def past(self, rng: random.Random) -> tuple[str, date]:
        t = self.today
        if rng.random() < 0.4:
            return "yesterday", t - timedelta(days=1)
        d = t - timedelta(days=rng.randint(2, 14))
        return f"{MONTHS[d.month - 1]} {d.day}", d


# --------------------------------------------------------------------------- vocabularies

ACHIEVEMENTS = [
    ("finished the lab report", "Finished the lab report"), ("aced the networking quiz", "Aced the networking quiz"),
    ("fixed the build pipeline", "Fixed the build pipeline"), ("hit my savings target", "Hit my savings target"),
    ("cooked every night this week", "Cooked every night this week"), ("gave my first presentation", "Gave my first presentation"),
    ("cleared my inbox", "Cleared my inbox"), ("booked my flight home", "Booked my flight home"),
    ("learned the whole IELTS vocabulary list", "Learned the whole IELTS vocabulary list"), ("went to the gym five times", "Went to the gym five times"),
    ("paid off my credit card", "Paid off my credit card"), ("published my first blog post", "Published my first blog post"),
    ("mentored a new teammate", "Mentored a new teammate"), ("finished reading the algorithms book", "Finished reading the algorithms book"),
    ("deployed the app to production", "Deployed the app to production"), ("got a distinction on my project", "Got a distinction on my project"),
    ("renewed my library card", "Renewed my library card"), ("tidied my whole desk", "Tidied my whole desk"),
    ("called my grandmother", "Called my grandmother"), ("completed the Python course", "Completed the Python course"),
    ("won the hackathon", "Won the hackathon"), ("wrote 2000 words of the report", "Wrote 2000 words of the report"),
    ("opened a bank account", "Opened a bank account"), ("registered for the conference", "Registered for the conference"),
    ("passed my driving theory test", "Passed my driving theory test"), ("sorted out my housing contract", "Sorted out my housing contract"),
    ("meditated for ten days straight", "Meditated for ten days straight"), ("cut my screen time in half", "Cut my screen time in half"),
]
TASK_TITLES = [
    "Book dentist appointment", "Submit expense report", "Buy a birthday gift for Ada", "Renew my gym membership", "Prepare the sprint demo",
    "Update my CV", "Email the landlord about the heater", "Review pull request 214", "Pay the electricity bill", "Order printer ink",
    "Plan the team offsite", "Back up my laptop", "Write the project proposal", "Call the bank about the card", "Clean out the garage",
    "Register for the exam", "Fix the broken link on the website", "Schedule a haircut", "Send the invoice to the client", "Finish the onboarding slides",
    "Renew the TLS certificates", "Pick up the parcel", "Study for the cloud security exam", "Refill my prescription", "Cancel the old subscription",
    "Water the plants", "Draft the quarterly newsletter", "Reply to the recruiter", "Set up the new router", "Collect the signed forms",
]
TASK_KEYS = ["dentist", "expense report", "birthday gift", "gym membership", "sprint demo", "CV", "landlord", "pull request", "electricity", "printer ink",
             "offsite", "laptop", "proposal", "bank", "garage", "exam", "broken link", "haircut", "invoice", "onboarding", "TLS", "parcel",
             "cloud security", "prescription", "subscription", "plants", "newsletter", "recruiter", "router", "signed forms"]
NOTE_TITLES = ["Reading list", "Project retrospective", "Ideas for the app", "Weekly goals", "Interview prep", "Budget plan", "Trip packing list",
               "Book summary", "Gym routine", "Recipe ideas", "Questions for my supervisor", "Lecture notes: databases", "Gratitude log", "Learning plan"]
NOTE_BODIES = ["Start with the first three chapters.", "Things that went well and what to change.", "Offline mode, dark theme, and sharing.",
               "Finish the draft and book the review.", "Practice the system design questions.", "Rent, food, transport, savings.",
               "Charger, adapter, medication, headphones.", "Main argument and three takeaways.", "Push day, pull day, legs.",
               "Try the lentil stew and the baked rice.", "Ask about the timeline and the methodology.", "Normal forms and indexes.",
               "Three good things from today.", "Two hours of practice every weekday."]
CATEGORIES = ["Planning", "Learning", "Wellbeing", "Work", "Personal", "Journal", "Inbox"]
SEARCH_WORDS = ["budget", "recipe", "interview", "reading", "gym", "database", "trip", "goals", "supervisor", "gratitude"]
MEALS_TEXT = {"Breakfast": ["porridge with honey", "scrambled eggs and toast", "yoghurt and fruit", "pancakes", "akara and pap"],
              "Lunch": ["chicken salad", "rice and beans", "tomato soup and bread", "pasta with pesto", "wrap with hummus"],
              "Dinner": ["grilled salmon and vegetables", "beef stew with rice", "vegetable curry", "spaghetti bolognese", "fried plantain and eggs"]}
PROJECTS = ["Home", "Work", "Study", "Health", "Finance"]
SUBTASK_SETS = [["research", "write", "review"], ["gather documents", "fill the form", "submit"], ["plan", "build", "test", "ship"],
                ["draft", "get feedback", "finalise"], ["outline", "first pass", "polish"]]


# --------------------------------------------------------------------------- one example


@dataclass
class Example:
    agent: str
    today: str
    messages: list[dict]
    kind: str  # call | none | qa
    template: str


def sys_msg(agent: str, today: str) -> dict:
    return {"role": "system", "content": tc.build_system(agent, today)}


def call_msg(name: str, args: dict) -> dict:
    return {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": name, "arguments": args}}]}


def tool_msg(result) -> dict:
    return {"role": "tool", "content": result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)}


def clean(args: dict) -> dict:
    return {k: v for k, v in args.items() if v is not None}


def styled(text: str, rng: random.Random) -> str:
    """Light variation in how people type: sometimes lowercase and without final punctuation."""
    r = rng.random()
    if r < 0.12:
        return text[:1].lower() + text[1:].rstrip(".!")
    if r < 0.18:
        return text.rstrip(".")
    return text


def pick(rng: random.Random, templates: list[str], split: str, name: str) -> tuple[str, str]:
    """A template for the split: val uses the held-out 4th of every 4 (by index), train the rest. Returns (template, id)."""
    idx = [i for i in range(len(templates)) if (i % 4 == 3) == (split == "val")]
    if not idx:  # a short list: share the templates
        idx = list(range(len(templates)))
    i = rng.choice(idx)
    return templates[i], f"{name}#{i}"


# --------------------------------------------------------------------------- intents (one function per kind of request)
# Each takes (rng, dates, split) and returns (agent, template_id, user_text, call_name, args, result, answer)


def i_wins_log(rng, dt, split):
    phrase, text = rng.choice(ACHIEVEMENTS)
    t, tid = pick(rng, ["Log a win: {p}", "Add a win - {p}", "I {p} - put that in my wins", "Record this win: {p}", "Note down a win: I {p}",
                        "Please add to my wins that I {p}", "Win of the day: {p}", "Save a win for me: {p}"], split, "wins_log")
    result = {"ok": True, "id": rng.randint(20, 400), "text": text}
    ans = rng.choice([f"Logged: “{text}”.", f"Done - I added “{text}” to your wins.", f"Nice one! I've saved “{text}” as a win."])
    return "wins", tid, fill(t, p=phrase), "wins__log_win", {"text": text}, result, ans


def i_wins_list(rng, dt, split):
    t, tid = pick(rng, ["Show my wins", "List what I've accomplished", "What have I achieved lately?", "Pull up my wins", "Which wins have I logged?",
                        "Let me see my recent achievements", "Read me my wins", "What are my latest wins?"], split, "wins_list")
    items = [{"id": 100 + i, "text": a[1]} for i, a in enumerate(rng.sample(ACHIEVEMENTS, rng.choice([0, 2, 3, 4])))]
    ans = "You haven't logged any wins yet. Tell me one and I'll add it." if not items else "Your latest wins: " + "; ".join(i["text"] for i in items) + "."
    return "wins", tid, t, "wins__list_wins", {}, items, ans


ENERGY_WORDS = {"Low": ["exhausted", "drained", "really tired", "low on energy"], "Okay": ["okay", "so-so", "fine"], "Steady": ["steady", "balanced", "stable"],
                "High": ["energetic", "full of energy", "great", "buzzing"]}


def i_well_log(rng, dt, split):
    energy = rng.choice(list(ENERGY_WORDS))
    sleep = rng.choice([4.5, 5, 6, 6.5, 7, 7.5, 8, 9])
    parts, args = [], {}
    if rng.random() < 0.8:
        args["energy"] = energy
        parts.append(f"feeling {rng.choice(ENERGY_WORDS[energy])}")
    if rng.random() < 0.75:
        args["sleep_hours"] = sleep
        parts.append(rng.choice([f"slept {sleep:g} hours", f"{sleep:g} hours of sleep", f"got {sleep:g}h of sleep"]))
    if rng.random() < 0.5:
        g = rng.randint(2, 10)
        args["water_glasses"] = g
        parts.append(rng.choice([f"{g} glasses of water", f"drank {g} glasses of water"]))
    if rng.random() < 0.45:
        m = rng.choice([15, 20, 30, 45, 60, 90])
        args["movement_minutes"] = m
        parts.append(rng.choice([f"walked {m} minutes", f"{m} minutes of exercise", f"worked out for {m} minutes"]))
    if not args:
        args["energy"], parts = "Okay", ["feeling okay"]
    when = ""
    if rng.random() < 0.25:
        w, d = dt.past(rng)
        args["date"] = dt.iso(d)
        when = f" for {w}"
    t, tid = pick(rng, ["Log my check-in{when}: {p}", "Check-in{when}: {p}", "Record today's wellbeing{when} - {p}", "Update my wellness log{when}: {p}",
                        "Add a check-in{when}. I'm {p}", "Log this{when}: {p}"], split, "well_log")
    result = {"ok": True, "date": args.get("date", dt.iso(dt.today))}
    bits = [f"energy {args['energy']}"] if "energy" in args else []
    bits += [f"{args['sleep_hours']:g} h sleep"] if "sleep_hours" in args else []
    bits += [f"{args['water_glasses']} glasses of water"] if "water_glasses" in args else []
    bits += [f"{args['movement_minutes']} min of movement"] if "movement_minutes" in args else []
    ans = rng.choice([f"Logged your check-in: {', '.join(bits)}.", f"Done - I saved {', '.join(bits)}."])
    return "wellness", tid, fill(t, p=", ".join(parts), when=when), "wellness__log_checkin", args, result, ans


def i_well_list(rng, dt, split):
    d1, d2 = sorted([dt.past(rng)[1], dt.past(rng)[1]])
    if rng.random() < 0.5 and d1 != d2:
        t, tid = pick(rng, ["Show my check-ins from {a} to {b}", "List check-ins between {a} and {b}", "What did I log from {a} until {b}?", "Pull up my wellness entries from {a} to {b}"], split, "well_list_range")
        args = {"from": dt.iso(d1), "to": dt.iso(d2)}
        text = fill(t, a=f"{MONTHS[d1.month - 1]} {d1.day}", b=f"{MONTHS[d2.month - 1]} {d2.day}")
    else:
        n = rng.choice([3, 5, 7, 10])
        t, tid = pick(rng, ["Show my last {n} check-ins", "List my latest {n} wellness entries", "Give me the {n} most recent check-ins", "What were my last {n} check-ins?"], split, "well_list_n")
        args, text = {"limit": n}, fill(t, n=n)
    items = [{"date": dt.iso(dt.today - timedelta(days=i + 1)), "energy": rng.choice(list(ENERGY_WORDS)), "sleep_hours": rng.choice([5, 6, 7, 8])} for i in range(rng.choice([0, 2, 3]))]
    ans = "There are no check-ins in that range." if not items else "Here is what you logged: " + "; ".join(f"{i['date']}: {i['energy']} energy, {i['sleep_hours']} h sleep" for i in items) + "."
    return "wellness", tid, text, "wellness__list_checkins", args, items, ans


def i_well_summary(rng, dt, split):
    n = rng.choice([3, 5, 7, 10, 14, 21, 30])
    t, tid = pick(rng, ["Summarise my wellbeing over the last {n} days", "Averages for the past {n} days, please", "How was my sleep and energy over {n} days?",
                        "Give me a {n}-day wellness summary", "What do my last {n} days of check-ins add up to?"], split, "well_summary")
    r = {"days": n, "avg_sleep_hours": round(rng.uniform(5, 8.5), 1), "avg_water": round(rng.uniform(3, 8), 1), "avg_movement": rng.choice([15, 25, 40])}
    ans = f"Over the last {n} days you averaged {r['avg_sleep_hours']} hours of sleep, {r['avg_water']} glasses of water and {r['avg_movement']} minutes of movement."
    return "wellness", tid, fill(t, n=n), "wellness__wellness_summary", {"days": n}, r, ans


def i_notes_create(rng, dt, split):
    title, body, cat = rng.choice(NOTE_TITLES), rng.choice(NOTE_BODIES), rng.choice(CATEGORIES)
    use_cat, use_body = rng.random() < 0.5, rng.random() < 0.7
    t, tid = pick(rng, ["Create a note called {t}{b}{c}", "Write a note titled {t}{b}{c}", "New note: {t}{b}{c}", "Save a note named {t}{b}{c}",
                        "Make a note \"{t}\"{b}{c}", "Start a note about {t}{b}{c}"], split, "notes_create")
    args = clean({"title": title, "body": body if use_body else None, "category": cat if use_cat else None})
    text = fill(t, t=title, b=f" with the text: {body}" if use_body else "", c=f", in {cat}" if use_cat else "")
    ans = rng.choice([f"I created the note “{title}”" + (f" in {cat}." if use_cat else "."), f"Done - “{title}” is saved" + (f" under {cat}." if use_cat else ".")])
    return "notes", tid, text, "notes__create_note", args, {"ok": True, "id": rng.randint(5, 90), "title": title}, ans


def i_notes_list(rng, dt, split):
    mode = rng.choice(["cat", "search", "recent"])
    if mode == "cat":
        cat = rng.choice(CATEGORIES)
        args = {"category": cat}
        text = rng.choice([f"Show my {cat} notes", f"List everything in my {cat} category", f"What's in {cat}?", f"Open the {cat} notes list"])
    elif mode == "search":
        w = rng.choice(SEARCH_WORDS)
        args = {"search": w}
        text = rng.choice([f"Find my notes about {w}", f"Search my notes for {w}", f"Any notes mentioning {w}?", f"Look up notes on {w}"])
    else:
        args, text = {"limit": 5}, rng.choice(["Show my five latest notes", "List my 5 newest notes", "Give me my 5 most recent notes"])
    items = [{"id": 30 + i, "title": rng.choice(NOTE_TITLES), "category": args.get("category") or rng.choice(CATEGORIES)} for i in range(rng.choice([0, 1, 3]))]
    ans = "I didn't find any matching notes." if not items else f"Found {len(items)}: " + "; ".join(i["title"] for i in items) + "."
    return "notes", f"notes_list_{mode}", text, "notes__list_notes", args, items, ans


def i_notes_update(rng, dt, split):
    title, extra = rng.choice(NOTE_TITLES), rng.choice(NOTE_BODIES)
    if rng.random() < 0.55:
        t, tid = pick(rng, ["Add '{x}' to the end of my {t} note", "Append \"{x}\" to the note {t}", "Tack '{x}' onto {t}", "In my {t} note, add this line: {x}"], split, "notes_append")
        args, ans, text = {"note": title, "body": extra, "append": True}, f"I added that line to “{title}”.", fill(t, x=extra, t=title)
    else:
        cat = rng.choice(CATEGORIES)
        t, tid = pick(rng, ["Move my {t} note to {c}", "Change the category of {t} to {c}", "File the note {t} under {c}", "Put {t} in {c}"], split, "notes_category")
        args, ans, text = {"note": title, "category": cat}, f"“{title}” is now in {cat}.", fill(t, t=title, c=cat)
    return "notes", tid, text, "notes__update_note", args, {"ok": True, "title": title}, ans


def i_notes_get(rng, dt, split):
    title, body = rng.choice(NOTE_TITLES), rng.choice(NOTE_BODIES)
    t, tid = pick(rng, ["Open my {t} note", "Show me the note {t}", "Read the note called {t}", "What does my {t} note say?"], split, "notes_get")
    return "notes", tid, fill(t, t=title), "notes__get_note", {"note": title}, {"id": 12, "title": title, "body": body}, f"“{title}” says: {body}"


PRIORITIES = ["Low", "Medium", "High", "Urgent"]
PRIO_WORDS = {"Low": ["low priority"], "Medium": ["medium priority"], "High": ["high priority", "important"], "Urgent": ["urgent", "top priority"]}


def i_task_create(rng, dt, split):
    title = rng.choice(TASK_TITLES)
    args, extra = {"title": title}, []
    if rng.random() < 0.65:
        w, d = dt.phrase(rng)
        args["due"] = dt.iso(d)
        extra.append(f"due {bare(w)}")
    if rng.random() < 0.4:
        p = rng.choice(PRIORITIES)
        args["priority"] = p
        extra.append(rng.choice(PRIO_WORDS[p]))
    if rng.random() < 0.2:
        proj = rng.choice(PROJECTS)
        args["project"] = proj
        extra.append(f"in the {proj} project")
    t, tid = pick(rng, ["Add a task: {t}{e}", "Create a task to {tl}{e}", "New task - {t}{e}", "Remind me to {tl}{e}", "Put \"{t}\" on my list{e}",
                        "I need a task for {tl}{e}"], split, "task_create")
    text = fill(t, t=title, tl=title[0].lower() + title[1:], e=(", " + ", ".join(extra)) if extra else "")
    bits = [f"due {dt.nice(date.fromisoformat(args['due']))}"] if "due" in args else []
    bits += [f"priority {args['priority']}"] if "priority" in args else []
    ans = f"I added “{title}”" + (f" ({', '.join(bits)})." if bits else ".")
    return "tasks", tid, text, "tasks__create_task", args, {"ok": True, "id": rng.randint(50, 300), "title": title}, ans


def i_task_status(rng, dt, split):
    key, status = rng.choice(TASK_KEYS), rng.choice(["Done", "In progress", "Waiting", "To do"])
    verbs = {"Done": ["Mark the {k} task as done", "I finished the {k} task", "Complete the {k} task", "The {k} task is done"],
             "In progress": ["Start the {k} task", "I'm working on the {k} task now", "Set the {k} task to in progress", "Begin the {k} task"],
             "Waiting": ["The {k} task is blocked, set it to waiting", "Mark the {k} task as waiting", "I'm waiting on someone for the {k} task"],
             "To do": ["Reopen the {k} task", "Put the {k} task back to to-do", "Move the {k} task back to the to-do list"]}
    t, tid = pick(rng, verbs[status], split, f"task_status_{status}")
    ans = {"Done": f"Marked the {key} task as done.", "In progress": f"The {key} task is now in progress.", "Waiting": f"The {key} task is set to waiting.", "To do": f"The {key} task is back on your to-do list."}[status]
    return "tasks", tid, fill(t, k=key), "tasks__set_task_status", {"task": key, "status": status}, {"ok": True, "status": status}, ans


def i_task_list(rng, dt, split):
    mode = rng.choice(["status", "due", "search", "type"])
    if mode == "status":
        st = rng.choice(["To do", "In progress", "Waiting", "Done"])
        text, args = rng.choice([f"Show my {st.lower()} tasks", f"List everything that's {st.lower()}", f"What tasks are {st.lower()}?"]), {"status": st}
    elif mode == "due":
        d = dt.phrase(rng)[1]
        text = rng.choice([f"What's due before {MONTHS[d.month - 1]} {d.day}?", f"Show tasks due by {MONTHS[d.month - 1]} {d.day}", f"Anything due before {d.day} {MONTHS[d.month - 1]}?"])
        args = {"due_before": dt.iso(d)}
    elif mode == "search":
        k = rng.choice(TASK_KEYS)
        text, args = rng.choice([f"Find tasks about {k}", f"Search my tasks for {k}", f"Do I have a task mentioning {k}?"]), {"search": k}
    else:
        ty = rng.choice(["Bug", "Story"])
        text, args = rng.choice([f"List my {ty.lower()}s", f"Show all {ty.lower()}s", f"What {ty.lower()}s do I have?"]), {"type": ty}
    items = [{"id": 200 + i, "title": rng.choice(TASK_TITLES), "due": dt.iso(dt.today + timedelta(days=rng.randint(1, 20))), "status": args.get("status", "To do")} for i in range(rng.choice([0, 2, 3]))]
    ans = "Nothing matches that." if not items else "I found: " + "; ".join(f"{i['title']} (due {dt.nice(date.fromisoformat(i['due']))})" for i in items) + "."
    return "tasks", f"task_list_{mode}", text, "tasks__list_tasks", args, items, ans


def i_task_update(rng, dt, split):
    key = rng.choice(TASK_KEYS)
    if rng.random() < 0.6:
        w, d = dt.phrase(rng)
        t, tid = pick(rng, ["Move the {k} task to {w}", "Push the {k} task to {w}", "Reschedule {k} to {w}", "Change the {k} task's due date to {w}"], split, "task_due")
        args, ans, text = {"task": key, "due": dt.iso(d)}, f"The {key} task is now due {dt.nice(d)}.", fill(t, k=key, w=bare(w))
    else:
        p = rng.choice(PRIORITIES)
        t, tid = pick(rng, ["Make the {k} task {w}", "Set the priority of {k} to {p}", "Bump the {k} task to {p} priority", "The {k} task is {w} now"], split, "task_prio")
        args, ans, text = {"task": key, "priority": p}, f"The {key} task now has {p} priority.", fill(t, k=key, w=PRIO_WORDS[p][0], p=p)
    return "tasks", tid, text, "tasks__update_task", args, {"ok": True}, ans


def i_task_subtasks(rng, dt, split):
    key, subs = rng.choice(TASK_KEYS), rng.choice(SUBTASK_SETS)
    t, tid = pick(rng, ["Add subtasks to the {k} task: {s}", "Break the {k} task into: {s}", "For the {k} task I need these steps: {s}", "Split {k} into {s}"], split, "task_subtasks")
    s = ", ".join(subs[:-1]) + " and " + subs[-1]
    ans = f"I added {len(subs)} subtasks to the {key} task: {', '.join(subs)}."
    return "tasks", tid, fill(t, k=key, s=s), "tasks__add_subtasks", {"task": key, "subtasks": [{"title": x} for x in subs]}, {"ok": True, "added": len(subs)}, ans


def i_task_get(rng, dt, split):
    key = rng.choice(TASK_KEYS)
    t, tid = pick(rng, ["Show me the {k} task", "What's the status of the {k} task?", "Open the {k} task", "Details for the {k} task, please"], split, "task_get")
    r = {"id": 77, "title": f"Task about {key}", "status": rng.choice(["To do", "In progress"]), "due": dt.iso(dt.today + timedelta(days=5)), "subtasks": []}
    return "tasks", tid, fill(t, k=key), "tasks__get_task", {"task": key}, r, f"“{r['title']}” is {r['status'].lower()}, due {dt.nice(date.fromisoformat(r['due']))}."


def i_cal_day(rng, dt, split):
    if rng.random() < 0.5:
        w, d = dt.phrase(rng)
        t, tid = pick(rng, ["What's on my calendar {w}?", "What do I have {w}?", "Anything scheduled {w}?", "Show me my day {w}"], split, "cal_day")
        text, args = fill(t, w=at(w)), {"date": dt.iso(d)}
    else:
        t, tid = pick(rng, ["What's on today?", "Show me today's plan", "What do I have scheduled today?", "Anything due today?"], split, "cal_today")
        text, args, d = t, {}, dt.today
    items = {"date": dt.iso(d), "tasks": [{"title": rng.choice(TASK_TITLES)} for _ in range(rng.choice([0, 1, 2]))], "meals": {}}
    ans = f"Nothing is scheduled for {dt.nice(d)}." if not items["tasks"] else f"On {dt.nice(d)} you have: " + "; ".join(x["title"] for x in items["tasks"]) + "."
    return "calendar", tid, text, "calendar__get_day", args, items, ans


def i_cal_agenda(rng, dt, split):
    n = rng.choice([3, 5, 7, 10, 14])
    t, tid = pick(rng, ["Show my agenda for the next {n} days", "What's coming up over the next {n} days?", "Give me the agenda from today for {n} days", "Plan view for the coming {n} days, please"], split, "cal_agenda")
    args = {"from": dt.iso(dt.today), "to": dt.iso(dt.today + timedelta(days=n - 1))}
    items = [{"date": dt.iso(dt.today + timedelta(days=i)), "tasks": [{"title": rng.choice(TASK_TITLES)}]} for i in range(rng.choice([0, 2, 3]))]
    ans = "Your agenda is clear for that period." if not items else "Coming up: " + "; ".join(f"{dt.nice(date.fromisoformat(d['date']))}: {d['tasks'][0]['title']}" for d in items) + "."
    return "calendar", tid, fill(t, n=n), "calendar__get_agenda", args, items, ans


def i_cal_move(rng, dt, split):
    key = rng.choice(TASK_KEYS)
    w, d = dt.phrase(rng)
    t, tid = pick(rng, ["Move the {k} task to {w}", "Reschedule the {k} task for {w}", "Shift {k} to {w}", "Put the {k} task on {w} instead"], split, "cal_move")
    return "calendar", tid, fill(t, k=key, w=bare(w)), "tasks__update_task", {"task": key, "due": dt.iso(d)}, {"ok": True}, f"I moved the {key} task to {dt.nice(d)}."


def i_meal_plan(rng, dt, split):
    t, tid = pick(rng, ["What do I have planned to eat this week?", "Show the meal plan for the next week", "What am I eating this week?", "Show my planned meals"], split, "meal_get")
    plan = {dt.iso(dt.today + timedelta(days=i)): {"Breakfast": None, "Lunch": rng.choice(MEALS_TEXT["Lunch"]), "Dinner": None} for i in range(rng.choice([1, 2]))}
    return "meals", tid, t, "meals__get_meal_plan", {}, plan, "Planned: " + "; ".join(f"{dt.nice(date.fromisoformat(k))} lunch: {v['Lunch']}" for k, v in plan.items()) + ". The other slots are empty."


def i_meal_set(rng, dt, split):
    slots = []
    for _ in range(rng.choice([1, 1, 2])):
        w, d = dt.phrase(rng)
        meal = rng.choice(["Breakfast", "Lunch", "Dinner"])
        slots.append((w, d, meal, rng.choice(MEALS_TEXT[meal])))
    t, tid = pick(rng, ["Set {m} {w} to {x}", "Plan {m} for {w}: {x}", "Put {x} down for {m} {w}", "For {m} {w} I'll have {x}"], split, "meal_set")
    text = " and ".join(fill(t, m=m.lower(), w=at(w), x=x) for w, d, m, x in slots)
    args = {"meals": [{"date": dt.iso(d), "meal": m, "text": x} for w, d, m, x in slots]}
    ans = "Planned " + "; ".join(f"{m.lower()} on {dt.nice(d)}: {x}" for w, d, m, x in slots) + "."
    return "meals", tid, text, "meals__set_meals", args, {"ok": True, "set": len(slots)}, ans


def i_meal_clear(rng, dt, split):
    w, d = dt.phrase(rng)
    meal = rng.choice(["Breakfast", "Lunch", "Dinner"])
    t, tid = pick(rng, ["Clear {m} {w}", "Remove {m} from {w}", "Empty the {m} slot {w}", "I won't be eating {m} {w}, clear it"], split, "meal_clear")
    return "meals", tid, fill(t, m=meal.lower(), w=at(w)), "meals__set_meals", {"meals": [{"date": dt.iso(d), "meal": meal, "text": ""}]}, {"ok": True, "set": 1}, f"Cleared {meal.lower()} on {dt.nice(d)}."


INTENTS: dict[str, list[tuple[Callable, int]]] = {
    "wins": [(i_wins_log, 3), (i_wins_list, 1)],
    "wellness": [(i_well_log, 4), (i_well_list, 1), (i_well_summary, 1)],
    "notes": [(i_notes_create, 3), (i_notes_list, 2), (i_notes_update, 2), (i_notes_get, 1)],
    "tasks": [(i_task_create, 4), (i_task_status, 3), (i_task_list, 3), (i_task_update, 2), (i_task_subtasks, 1), (i_task_get, 1)],
    "calendar": [(i_cal_day, 3), (i_cal_agenda, 2), (i_cal_move, 2)],
    "meals": [(i_meal_plan, 1), (i_meal_set, 3), (i_meal_clear, 1)],
}

GREETINGS = ["Hello", "Hey there", "Good evening", "Hi there", "Morning!", "Hey", "Howdy", "Hello again"]
THANKS = ["Thank you!", "That's everything, thanks", "Cheers, that helps", "Thanks a lot", "Great, thank you", "Perfect, thanks!"]


def none_example(agent: str, rng: random.Random) -> tuple[str, str, str]:
    a = tc.load_agents()[agent]
    if rng.random() < 0.5:
        return "none_greet", rng.choice(GREETINGS), f"Hi! I'm {a['Label']}, the agent for {a['Feature']}. What would you like to do?"
    return "none_thanks", rng.choice(THANKS), rng.choice(["You're welcome! Tell me if you need anything else.", "Glad to help. I'm here whenever you need me."])


# --------------------------------------------------------------------------- the set


def load_qa() -> list[dict]:
    if not QA_PATH.exists():
        return []
    rows = [json.loads(line) for line in QA_PATH.read_text("utf-8").splitlines() if line.strip()]
    low = [b.lower() for b in BANNED]
    return [r for r in rows if not any(b in (r["question"] + r["answer"]).lower() for b in low) and len(r["answer"]) < 420]


def build(seed: int, counts: dict[str, int], n_none: int, n_qa: int, val_fraction: float = 0.12) -> tuple[list[Example], list[Example]]:
    rng = random.Random(seed)
    train: list[Example] = []
    val: list[Example] = []
    qa = load_qa()
    seen: set[str] = set()

    def stamp() -> Dates:
        return Dates(date(2026, 9, 1) + timedelta(days=rng.randint(0, 200)))

    for agent, n in counts.items():
        funcs, weights = zip(*INTENTS[agent])
        n_val = max(2, round(n * val_fraction))
        for i in range(n + n_val):
            split = "val" if i >= n else "train"
            for _ in range(20):  # a few tries to avoid duplicate requests
                dt = stamp()
                fn = rng.choices(funcs, weights)[0]
                ag, tid, user, name, args, result, ans = fn(rng, dt, split)
                user = styled(user, rng)
                key = f"{ag}|{user}|{json.dumps(args, sort_keys=True)}"
                if key not in seen:
                    seen.add(key)
                    break
            today = dt.iso(dt.today)
            msgs = [sys_msg(ag, today), {"role": "user", "content": user}, call_msg(name, clean(args)), tool_msg(result), {"role": "assistant", "content": ans}]
            (val if split == "val" else train).append(Example(ag, today, msgs, "call", tid))

    agents = list(counts)
    for i in range(n_none):
        split = "val" if i % 8 == 7 else "train"
        ag = agents[i % len(agents)]
        tid, user, ans = none_example(ag, rng)
        today = stamp().iso(date(2026, 9, 1) + timedelta(days=rng.randint(0, 200)))
        (val if split == "val" else train).append(Example(ag, today, [sys_msg(ag, today), {"role": "user", "content": user}, {"role": "assistant", "content": ans}], "none", tid))
    rng.shuffle(qa)
    for i, row in enumerate(qa[:n_qa]):
        split = "val" if i % 8 == 7 else "train"
        ag = agents[i % len(agents)]
        today = (date(2026, 9, 1) + timedelta(days=rng.randint(0, 200))).isoformat()
        (val if split == "val" else train).append(Example(ag, today, [sys_msg(ag, today), {"role": "user", "content": row["question"]}, {"role": "assistant", "content": row["answer"]}], "qa", "qa"))
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


# --------------------------------------------------------------------------- checks and output


def problems(ex: Example) -> list[str]:
    """Anything wrong with an example: the gold call must be offered to the agent and pass the real schema."""
    errs = []
    for m in ex.messages:
        for call in m.get("tool_calls", []):
            fn = call["function"]
            schema = tc.full_schema_of(ex.agent, fn["name"])
            if schema is None:
                errs.append(f"{fn['name']} is not offered to {ex.agent}")
                continue
            errs += tc.validate_args(schema, fn["arguments"])
    return errs


def write_jsonl(path: Path, rows: list[Example]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for ex in rows:
            f.write(json.dumps({"agent": ex.agent, "today": ex.today, "kind": ex.kind, "template": ex.template, "messages": ex.messages}, ensure_ascii=False) + "\n")


def parse_counts(text: str) -> dict[str, int]:
    out = dict(DEFAULT_COUNTS)
    for part in filter(None, text.split(",")):
        k, v = part.split("=")
        out[k.strip()] = int(v)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--per-agent", default="", help="e.g. wins=40,tasks=70")
    ap.add_argument("--none", type=int, default=40)
    ap.add_argument("--qa", type=int, default=24)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args(argv)
    train, val = build(args.seed, parse_counts(args.per_agent), args.none, args.qa)
    bad = [(ex, p) for ex in train + val for p in problems(ex)]
    if bad:
        for ex, p in bad[:10]:
            print("INVALID:", ex.template, p)
        return 1
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "train.jsonl", train)
    write_jsonl(out / "val.jsonl", val)
    kinds: dict[str, int] = {}
    for ex in train:
        kinds[ex.kind] = kinds.get(ex.kind, 0) + 1
    print(f"train {len(train)} {kinds}  val {len(val)}  -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
