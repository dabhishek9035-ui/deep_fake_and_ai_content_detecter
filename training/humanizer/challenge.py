"""Authored, held-out prompts for text editing. No generator is shared with practice."""
import re


def unpack(text, kind):
    for line in text.strip().splitlines():
        cells = [s.replace(" // ", "\n\n") for s in line.split("|")]
        if kind == "keep":
            yield dict(src=cells[0], tgt=cells[0], task=kind)
        else:
            target, src, ref = cells
            assert target.casefold() in src.casefold() and target.casefold() not in ref.casefold()
            yield dict(src=src, tgt=ref, task=kind, target=target)


DEVELOPMENT = list(unpack("""a recommendation|I have a recommendation to make that we postpone the trip until spring.|I recommend postponing the trip until spring.
reach a decision|We have yet to reach a decision about where the festival will be held.|We have yet to decide where the festival will be held.
the question of whether|The panel is considering the question of whether to extend the deadline.|The panel is considering whether to extend the deadline.
in the vicinity of|The lost cat was last seen in the vicinity of the old bakery.|The lost cat was last seen near the old bakery.
be in attendance|Eva might be in attendance at the meeting on Friday.|Eva might attend the meeting on Friday.
as a result of the fact|The clock ran slow as a result of the fact that the battery was nearly dead.|The clock ran slow because the battery was nearly dead.
at a later date|I'd prefer to discuss the offer at a later date. // Please keep the details private until then.|I'd prefer to discuss the offer later. // Please keep the details private until then.
on a daily basis|The water level must be checked on a daily basis until the end of April.|The water level must be checked daily until the end of April.
for the duration of|The café will remain closed for the duration of the parade.|The café will remain closed during the parade.
in a timely manner|We need all six signed copies in a timely manner if we want the lease to start on Monday.|We need all six signed copies promptly if we want the lease to start on Monday.
in the amount of|I received a refund in the amount of $13 for the torn map.|I received a $13 refund for the torn map.
in relation to|Could you send any updates in relation to the plumbing issue?|Could you send any updates about the plumbing issue?""","edit"))
DEVELOPMENT += list(unpack("""I take the long way home when the river is high.
The first page is missing. Did anyone keep a copy?
The fare may increase by roughly 8% next year.
I can't tell whether she was joking.
The rain stopped. // An hour later the sun came out.
Grandpa still calls it the picture house.
We planted a row of beans along the wall.
Only the blue suitcase will fit under the seat.""","keep"))


TEST = list(unpack("""conducted an investigation|After three commuters complained, the transit office conducted an investigation into the delays on Route 6.|After three commuters complained, the transit office investigated the delays on Route 6.
in a position to|Until the lease is signed, I'm not in a position to promise you the larger room.|Until the lease is signed, I cannot promise you the larger room.
provided assistance|When the river flooded, our canoe club provided assistance to people stranded on the opposite bank.|When the river flooded, our canoe club helped people stranded on the opposite bank.
is a requirement|There is a requirement for all entrants to wear a helmet throughout the race.|All entrants are required to wear a helmet throughout the race.
made an attempt|At midnight I made an attempt to get the radio working again, but all I heard was static.|At midnight I tried to get the radio working again, but all I heard was static.
issued a reminder|Our landlord issued a reminder to us to take the bins out before 7 on Tuesday.|Our landlord reminded us to take the bins out before 7 on Tuesday.
with the exception of|All the paddles, with the exception of the red one, are stored under the stairs.|All the paddles except the red one are stored under the stairs.
on the grounds that|The judges rejected my photo on the grounds that it had been submitted after noon.|The judges rejected my photo because it had been submitted after noon.
has the ability to|A good opening sentence has the ability to make you forget you're on the train.|A good opening sentence is able to make you forget you're on the train.
prior to the commencement|Please switch your phone to silent prior to the commencement of the screening.|Please silence your phone before the screening begins.
in the absence of|In the absence of a reply from the owner, we will keep the puppy until Saturday.|Absent a reply from the owner, we will keep the puppy until Saturday.
is of the utmost importance|It is of the utmost importance that you save the original recording before trimming it.|It's essential to save the original recording before trimming it.
made a request|Our youngest player made a request for a break after the second set.|Our youngest player asked for a break after the second set.
in all likelihood|In all likelihood, the line outside the arena will be shorter after 9.|The line outside the arena will probably be shorter after 9.
subsequent to|Subsequent to the storm, a pair of owls moved into the abandoned shed.|After the storm, a pair of owls moved into the abandoned shed.
in the process of|While I was in the process of packing my tent, a fox ran past me.|While I was packing my tent, a fox ran past me.
on two separate occasions|The same suitcase turned up at our front door on two separate occasions last winter.|The same suitcase turned up at our front door twice last winter.
a sufficient number of|We finally have a sufficient number of players to field a team on Sunday.|We finally have enough players to field a team on Sunday.
under the impression|I was under the impression that the ticket covered both legs of the journey.|I thought the ticket covered both legs of the journey.
was an increase|There was an increase in the price of a day pass from $6 to $9 in July.|The price of a day pass rose from $6 to $9 in July.
it is my belief|It is my belief that the last verse works better without the drums.|I think the last verse works better without the drums.
give consideration|When you choose a campsite, please give consideration to the distance from drinking water.|When you choose a campsite, please consider how far it is from drinking water.
in order for|In order for us to use the coupon, the cashier needs to see the original email.|For us to use the coupon, the cashier needs to see the original email.
the manner in which|What surprised me was the manner in which the crowd fell silent after the whistle.|What surprised me was how the crowd fell silent after the whistle.
in the near future|We might need to find a new rehearsal space in the near future.|We might need to find a new rehearsal space soon.
be of help|A simple drawing of the area could be of help to visitors who arrive after dark.|A simple drawing of the area could help visitors who arrive after dark.
due to the fact|The ferry may be late this evening due to the fact that fog is moving in.|The ferry may be late this evening because fog is moving in.
the possibility exists|The possibility exists that the smaller motor could run for approximately 3 hours on one charge.|The smaller motor could run for approximately 3 hours on one charge.
take into consideration|You should take into consideration the extra time needed to change trains at York.|You should consider the extra time needed to change trains at York.
make use of|Hikers can make use of the dry room beside the entrance unless the sign says otherwise.|Hikers can use the dry room beside the entrance unless the sign says otherwise.
until such time as|The deposit will stay in your account until such time as the keys are returned.|The deposit will stay in your account until the keys are returned.
at the present moment|At the present moment we do not know whether the second parcel has left Lisbon.|We do not yet know whether the second parcel has left Lisbon.
in respect of|Please email june@example.org in respect of any changes to your booking. // Include your surname and the date you arrive.|Please email june@example.org about any changes to your booking. // Include your surname and the date you arrive.
owing to the fact|The rink is closed owing to the fact that the ice is too thin. // We will check it again at noon.|The rink is closed because the ice is too thin. // We will check it again at noon.
for the sole purpose of|My aunt drove 40 miles for the sole purpose of seeing my first play. // I spotted her in the front row just before the curtain went up.|My aunt drove 40 miles just to see my first play. // I spotted her in the front row just before the curtain went up.
brought to my attention|It has been brought to my attention that the left speaker buzzes. // If you hear it too, please tell me which track was playing.|I've heard that the left speaker buzzes. // If you hear it too, please tell me which track was playing.
as to whether|Nico said, “Give it a week.” // I'm still unsure as to whether the glue will hold in the rain.|Nico said, “Give it a week.” // I'm still unsure whether the glue will hold in the rain.
carried out a search|Two hikers carried out a search of the lower trail before sunset. // They found the missing glove beside a stream.|Two hikers searched the lower trail before sunset. // They found the missing glove beside a stream.
with a view to|We tried three different paddles with a view to finding one that felt lighter. // The shortest one was my favorite.|We tried three different paddles to find one that felt lighter. // The shortest one was my favorite.
for the reason that|Our first performance had to be canceled for the reason that the roof leaked. // I still have the unused tickets in a shoebox.|Our first performance had to be canceled because the roof leaked. // I still have the unused tickets in a shoebox.""","edit"))

TEST += list(unpack("""I came for the music and stayed for the pie.
I left the spare key under the red flowerpot.
The kayak may drift if you let go of the rope.
At the moment, I'd rather walk.
The choir made a recording of that song in 1998.
We're still in the process of choosing a name.
Mira said, “Please don't tell anyone.”
I made the bed before I answered the door.
The dancers took their places just as the lights went out.
A little more salt might help, but taste it first.
The last bus to Leeds leaves at 10:45.
The museum will lend us the map for a week.
The smoke appears to come from the chimney next door.
Roughly 70 people showed up despite the rain.
I'm not sure how long the battery will last in the cold.
The first run took 7 seconds. The second took 11.
I couldn't believe how quiet the station was at noon.
If you find a green notebook, please call the front desk.
You can use my desk unless someone has already claimed it.
The second drawing looks like a rabbit to me.
The lantern went out halfway across the field.
The instructions say “Use cold water.” Are you sure this is right?
Please send both photos to lee@example.org by Thursday.
The odds are slim, but there's still a chance.
I think we should keep the first line exactly as it is.
You could hear a pin drop in that room.
Each ticket admits one adult and up to 3 children.
I don't mind waiting. // There's a bench by the pond.
The water's warm today. // Shall we go for a swim after lunch?
We lost the game by one point. // I was still smiling on the way home.
It's too soon to tell whether the seedlings will survive. // Let's check again next week.
The last page is blank. // I left it that way on purpose.""","keep"))


def validate_splits(rows, validation, test):
    def keys(items):
        return {re.sub(r"\W+", " ", r[k].casefold()).strip() for r in items for k in ("src","tgt")}
    a,b,c = map(keys, (rows,validation,test))
    if a & b or a & c or b & c:
        raise ValueError("Overlapping passages across partitions.")
