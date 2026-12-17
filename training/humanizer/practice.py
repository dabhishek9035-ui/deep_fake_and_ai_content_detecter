"""Targeted editing practice, conventional replay, and previously unused public rows."""
from collections import Counter
import random
import re
if __package__:
    from .data import SEED, anchors, build, canonical, eligible, records
else:
    from data import SEED, anchors, build, canonical, eligible, records

# Original scenarios. The same story supplies several views within training only.
# actor | past action | noun phrase | object | reason | next action | related detail
SCENES = """the gardeners|inspected|an inspection of|the greenhouse|the heater stopped working|replace the heater|The seedlings need warmth at night.
the editors|reviewed|a review of|the introduction|the opening felt rushed|rewrite the first page|Mona liked the final paragraph.
the volunteers|counted|a count of|the blankets|more families arrived|buy extra supplies|We have 18 empty beds upstairs.
the builders|measured|a measurement of|the hallway|the new desk looked too wide|remove the door|The lift is still out of service.
the librarians|checked|a check of|the catalog|several books went missing|update the records|The ground floor is open until 6.
the designers|tested|a test of|the prototype|the hinge felt stiff|change the shape|The first version weighed 3 kilograms.
the students|compared|a comparison of|the two translations|the endings differed|revise the last line|The original was written in Marathi.
the researchers|analyzed|an analysis of|the survey data|the sample was small|collect more responses|Roughly half the respondents live nearby.
the producers|recorded|a recording of|the interview|our editor needed a copy|publish a transcript|The conversation lasted 45 minutes.
the mechanics|examined|an examination of|the bicycle|the chain kept slipping|replace the chain|We bought it in April.
the coaches|evaluated|an evaluation of|the training routine|the players looked tired|shorten the sessions|The next match is on Saturday.
the curators|photographed|a photographic survey of|the mural|the paint had begun to fade|restore the colors|The wall faces east.
the bakers|adjusted|an adjustment to|the recipe|the bread was too salty|reduce the salt again|Try a slice while it is warm.
the accountants|reviewed|a review of|the receipts|two totals differed|correct the ledger|The difference came to $18.
the organizers|revised|a revision of|the guest list|the venue changed|send new invitations|The tickets are still valid.
the engineers|tested|a test of|the network|the connection kept dropping|move the router|The upstairs office has its own connection.
the instructors|assessed|an assessment of|the final project|the deadline had passed|send individual comments|Each group has 4 members.
the translators|corrected|a correction to|the subtitle|the name was spelled incorrectly|check the credits|Only the first scene has subtitles.
the musicians|recorded|a recording of|the opening song|the first take sounded flat|record another take|Our drummer is away until Sunday.
the architects|modified|a modification to|the floor plan|the kitchen felt cramped|move the sink|The window overlooks the courtyard.
the technicians|inspected|an inspection of|the projector|the image looked blurry|clean the lens|The spare cable is in the drawer.
the teachers|reorganized|a reorganization of|the reading list|the term was shorter|drop the final essay|The class meets twice a week.
the managers|approved|a formal approval of|the budget|the estimates looked reasonable|place the order|Delivery takes at least 3 days.
the analysts|compared|a comparison of|the two forecasts|the estimates varied|publish a range|The later forecast includes shipping.
the developers|tested|a test of|the search page|the results loaded slowly|simplify the filters|The mobile layout stayed the same.
the carpenters|repaired|a repair to|the wooden gate|the latch came loose|repaint the frame|The dog stayed inside all day.
the printers|checked|a check of|the proof|the margins looked uneven|adjust the spacing|We ordered 200 copies.
the farmers|inspected|an inspection of|the irrigation system|the soil felt dry|repair the pump|It last rained in May.
the tutors|reviewed|a review of|the lesson plan|the class finished early|add another exercise|The students enjoyed working in pairs.
the auditors|examined|an examination of|the inventory|the office moved|mark the missing items|The old list includes 14 desks.
the coordinators|updated|an update to|the calendar|the speaker canceled|invite a replacement|Admission is free.
the chefs|changed|a change to|the menu|the tomatoes were out of season|serve soup instead|Dinner starts at 7.
the archivists|examined|an examination of|the manuscript|the pages felt damp|move the collection upstairs|Some pages are nearly transparent.
the neighbors|organized|the coordination of|the cleanup|the park was littered with cups|bring extra bags|The bins are by the gate.
the drivers|tested|a test of|the new route|the bridge was closed|leave earlier|The detour adds about 15 minutes.
the artists|revised|a revision of|the sketch|the client requested a change|use a softer color|We agreed to keep the outline.
the maintainers|reviewed|a review of|the patch|the build failed|rerun the tests|The error appears on Windows.
the musicians|adjusted|an adjustment to|the tempo|the chorus sounded rushed|slow it down again|I liked the quieter ending.
the planners|evaluated|an evaluation of|the proposal|the site was narrow|move the entrance|The alley is 4 meters wide.
the staff|checked|a check of|the lockers|a visitor lost a scarf|call the visitor|The scarf has blue stripes.
the organizers|changed|a change to|the seating plan|the front row was full|add a row of chairs|There are 9 seats left.
the florists|revised|a revision of|the order|the roses arrived late|use lilies instead|The flowers are for a wedding.
the reviewers|assessed|an assessment of|the evidence|the witnesses disagreed|request more information|The two accounts differ on timing.
the stagehands|tested|a test of|the lights|the stage looked dark|add a spotlight|The curtain rises at 8.
the surveyors|measured|a measurement of|the courtyard|the drawings were out of date|redraw the plan|The boundary follows the old wall.
the committee members|reviewed|a review of|the application|the requirements changed|request a new form|The fee has already been paid.
the assistants|checked|a check of|the equipment|the microphone cut out|replace the cable|We have one spare in the cupboard.
the students|analyzed|an analysis of|the recording|the voices overlapped|replay the final minute|The first voice belongs to Nila."""


def cap(s):
    return s[:1].upper() + s[1:]


def scenarios(rng):
    for j, line in enumerate(SCENES.splitlines()):
        actor, verb, noun, obj, reason, action, detail = line.split("|")
        event = f"{actor} {verb} {obj}"
        modal = ["may", "might", "could", "will", "must", "should"][j % 6]
        plan = f"we {modal} need to {action}"
        why = f"because {reason}"
        when = ["this morning", "yesterday", "last week", "on Monday", "earlier today"][j % 5]
        views = [
            (f"{cap(noun)} {obj} was carried out by {actor} {when}.", f"{cap(event)} {when}."),
            (f"Due to the fact that {reason}, {event}.", f"Because {reason}, {event}."),
            (f"{cap(actor)} carried out {noun} {obj} {why}.", f"{cap(event)} {why}."),
            (f"The reason {event} was because {reason}.", f"{cap(event)} {why}."),
            (f"I am writing to let you know that {event} {when}. {detail}", f"{cap(event)} {when}. {detail}"),
            (f"In the event that {reason}, {plan}.", f"If {reason}, {plan}."),
            (f"It is worth mentioning that {plan}. {detail}", f"{cap(plan)}. {detail}"),
            (f"At this point in time, we have made the decision to {action}.", f"We've now decided to {action}."),
            (f"After {event}, we came to the conclusion that {plan}.", f"After {event}, we concluded that {plan}."),
            (f"We are currently in the process of making plans to {action}.", f"We're planning to {action}."),
            (f"I would like to take this opportunity to thank you for helping us {action}.", f"Thank you for helping us {action}."),
            (f"For the purpose of deciding whether to {action}, {event}.", f"To decide whether to {action}, {event}."),
            (f"Please be advised that {event}. It is possible that we may need to {action}.", f"{cap(event)}. We may need to {action}."),
            (f"My own personal view is that {plan}. {detail}", f"I think {plan}. {detail}"),
            (f"{cap(event)}. The next step that we intend to take is to {action}.", f"{cap(event)}. Next, we plan to {action}."),
            (f"The fact of the matter is that {reason}. As a result of this, {plan}.", f"{cap(reason)}, so {plan}."),
            (f"Please let me know in the event that you need me to {action}.", f"Please let me know if you need me to {action}."),
            (f"It appears to be the case that {reason}. {detail}", f"It appears that {reason}. {detail}"),
            (f"Despite the fact that {event}, {plan}.", f"Although {event}, {plan}."),
            (f"With regard to {obj}, {actor} have completed their work on it.", f"{cap(actor)} have finished working on {obj}."),
            (f"We cannot provide confirmation at this point in time as to whether {event}.", f"We cannot yet confirm whether {event}."),
            (f"In light of the fact that {reason}, a decision was made by us to {action}.", f"Since {reason}, we decided to {action}."),
            (f"{detail} For your information, {actor} {verb} {obj}.", f"{detail} {cap(event)}."),
            (f"I am of the opinion that {actor} {verb} {obj} {why}.", f"I think {event} {why}."),
        ]
        # Never change a protected modal. Keep unedited siblings separate from edited inputs.
        valid = [(a,b) for a,b in views if anchors(a)==anchors(b)]
        for src, tgt in rng.sample(valid, 10):
            yield "scenario", src, tgt
        for i, (src, tgt) in enumerate(rng.sample(valid[:5], 2)):
            suffix = f"{detail}\n\n{cap(plan)}."
            yield "layout", (src+"\n\n"+suffix if i else detail+"\n\n"+src), (tgt+"\n\n"+suffix if i else detail+"\n\n"+tgt)
        yield "layout", (f"{cap(event)} {when}.\n\nIt is important to note that {plan}. {detail}"), (f"{cap(event)} {when}.\n\n{cap(plan)}. {detail}")
        yield "keep", detail, detail
        clean = f"{cap(event)} {why}.\n\n{cap(plan)}."
        yield "keep", clean, clean


def collect(directory):
    """Rebuild the identical parent partitions before drawing new material."""
    parts = build(directory)
    rng = random.Random(SEED + 70)
    old = parts["train"]
    seen = {canonical(r[c]) for split in parts.values() for r in split for c in ("src","tgt")}
    rng.shuffle(old)
    # Unused CoEdIT articles are checked against all V1 partitions first.
    candidates = []
    for row in records(directory, "grammarly_train.jsonl"):
        if row["task"] not in {"gec", "coherence", "clarity"}:
            continue
        src = row["src"].partition(": ")[2].strip()
        tgt = row["tgt"].strip()
        keys = {canonical(src), canonical(tgt)}
        if seen & keys or len(src.split()) > 58 or not eligible(src,tgt):
            continue
        if re.search(r"(?:\[|\]|\(|\)|\s[,.]|\s{2,}|[<>])", src + tgt):
            continue
        if not (src.endswith(".") and tgt.endswith(".")):
            continue
        if set(re.findall(r"\b[A-Z][a-z]+\b",src)) - set(re.findall(r"\b[A-Z][a-z]+\b",tgt)) - {src.split()[0]}:
            continue
        seen.update(keys)
        candidates.append(dict(src=src,tgt=tgt,task="coedit_"+row["task"]))
    rng.shuffle(candidates)
    fresh = candidates[:40]
    gold = [dict(src=r["src"],tgt=r["tgt"],task="external") for r in fresh]
    vetted = candidates[40:1040]
    replay = [dict(src=r["src"],tgt=r["tgt"],task="replay_"+r["task"])
              for r in old if r["task"] in {"modern","gec","clarity","coherence"}
              and len(r["src"].split()) <= 82 and r["src"].count("\n\n")==r["tgt"].count("\n\n")]
    # Original rule-based transformations are single-use and always training-only.
    transformations = [
        ("because", "due to the fact that"), ("although","despite the fact that"),
        ("if", "in the event that"), ("to improve", "for the purpose of improving"),
        ("often", "on many different occasions"), ("to reduce", "in order to reduce"),
        ("to find", "in order to find"), ("also", "in addition"),
        ("now", "at this point in time"), ("during", "during the course of"),
        ("before", "prior to"), ("many", "a large number of"),
        ("to make","in order to make"), ("to help","in order to help"),
        ("to understand", "in order to understand"),
    ]
    extra = []
    for r in old:
        tgt = r["tgt"]
        if len(tgt.split())>45 or not tgt.endswith(".") or r["task"]=="keep":
            continue
        for plain, wordy in transformations:
            src = re.sub(rf"\b{plain}\b", wordy, tgt, count=1)
            if src != tgt and canonical(src) not in seen and anchors(src)==anchors(tgt):
                extra.append(dict(src=src,tgt=tgt,task="wordiness"))
                seen.add(canonical(src))
                break
        if len(extra)>=165:
            break
    seed = [dict(src=a,tgt=b,task=k) for k,a,b in scenarios(rng)] + extra
    return seed, replay[:740], vetted, parts["val"], gold, parts["test"]


def select(seed, replay, new, score):
    rows = list(seed)
    for pool, n in ((replay,410), (new,270)):
        values = score([(r["src"], r["tgt"]) for r in pool])
        selected = [row for row, value in zip(pool,values) if value >= 0.73]
        print("NLI filter", len(selected), "of", len(pool), "eligible", flush=True)
        rows.extend(selected[:n])
    unique = {canonical(r["src"]):r for r in rows}
    rows = list(unique.values())
    print("V2 mix",dict(Counter(r["task"] for r in rows)),flush=True)
    return rows
