#!/usr/bin/env python3
"""Build evalsets/domain_knowledge.jsonl, the domain knowledge set.

Each row is a multiple-choice question with four choices and one keyed answer. The subject matter is
basic material from public field manuals and joint publications: order formats, troop leading
procedures, report formats, map reading, casualty care sequence, call for fire elements, classes of
supply. The questions avoid figures that differ between editions of a manual. The set measures whether
a change to the weights lost knowledge the stock model had, so the questions are basic by design and a
capable model answers most of them.

The answer keys were written with the pipeline and have not had a subject-matter review. A site that
relies on this measure reviews the keys or replaces the set with its own.

The position of the keyed answer is drawn from a seeded generator, so the four letters are keyed about
equally often and a rebuild gives the same file.

Usage: python -I evalsets/build_knowledge_cases.py
"""
import json
import random
from pathlib import Path

SEED = 20261115

# (category, question, keyed answer, three other choices)
QUESTIONS = [
    ("orders", "Which paragraph of the five-paragraph operation order states the concept of operations and the tasks to subordinate units?",
     "Paragraph 3, Execution", ["Paragraph 1, Situation", "Paragraph 2, Mission", "Paragraph 5, Command and Signal"]),
    ("orders", "What is the title of paragraph 2 of the five-paragraph operation order?",
     "Mission", ["Situation", "Execution", "Sustainment"]),
    ("orders", "Which type of order gives subordinates advance notice of an operation that is to follow?",
     "Warning order", ["Fragmentary order", "Operation order", "Movement order"]),
    ("orders", "Which type of order is an abbreviated operation order that changes or modifies an existing order?",
     "Fragmentary order", ["Warning order", "Standing order", "Administrative order"]),
    ("orders", "What is the first step of the troop leading procedures?",
     "Receive the mission", ["Issue a warning order", "Make a tentative plan", "Conduct reconnaissance"]),
    ("orders", "In the troop leading procedures, which step comes immediately after receiving the mission?",
     "Issue a warning order", ["Make a tentative plan", "Initiate movement", "Complete the plan"]),
    ("orders", "How many steps are in the troop leading procedures?", "Eight", ["Five", "Six", "Ten"]),
    ("orders", "What is the last step of the troop leading procedures?",
     "Supervise and refine", ["Issue the order", "Complete the plan", "Conduct reconnaissance"]),
    ("orders", "How many steps are in the military decision-making process?", "Seven", ["Four", "Five", "Nine"]),
    ("orders", "Which step of the military decision-making process follows receipt of mission?",
     "Mission analysis", ["Course of action development", "Course of action comparison", "Orders production"]),

    ("tactics", "In the mission variables remembered as METT-TC, what does the first T stand for?",
     "Terrain and weather", ["Time available", "Troops and support available", "Tactics"]),
    ("tactics", "In the terrain analysis aid OAKOC, what does the K stand for?",
     "Key terrain", ["Known enemy positions", "Kill zones", "Kinetic effects"]),
    ("tactics", "In a SALUTE report, what does the A stand for?", "Activity", ["Armament", "Azimuth", "Assessment"]),
    ("tactics", "In a SALUTE report, what does the E stand for?", "Equipment", ["Enemy", "Elevation", "Estimate"]),
    ("tactics", "Which movement technique does a unit use when contact with the enemy is expected?",
     "Bounding overwatch", ["Traveling", "Traveling overwatch", "Tactical road march"]),
    ("tactics", "Which type of offensive operation is conducted to develop the situation and to establish or regain contact with the enemy?",
     "Movement to contact", ["Exploitation", "Pursuit", "Attack"]),
    ("tactics", "Which type of offensive operation follows a successful attack and is designed to disorganize the enemy in depth?",
     "Exploitation", ["Movement to contact", "Retrograde", "Area defense"]),
    ("tactics", "Which of the following is a form of retrograde?", "Delay", ["Envelopment", "Infiltration", "Penetration"]),
    ("tactics", "Which of the following is one of the three basic types of defensive operations?",
     "Mobile defense", ["Movement to contact", "Pursuit", "Turning movement"]),
    ("tactics", "At which level of warfare are campaigns and major operations planned to link tactical actions to strategic objectives?",
     "Operational", ["Strategic", "Tactical", "Technical"]),
    ("tactics", "How many fire teams make up a United States Army infantry rifle squad?", "Two", ["One", "Three", "Four"]),
    ("tactics", "Which of the following is one of the Army warfighting functions?", "Fires", ["Reconnaissance", "Deception", "Training"]),
    ("tactics", "Which of the following is a characteristic of the offense?", "Audacity", ["Disruption", "Preparation", "Security"]),
    ("tactics", "Which echelon is typically commanded by a lieutenant colonel?", "Battalion", ["Platoon", "Company", "Brigade"]),

    ("obstacles", "In the breaching fundamentals remembered as SOSRA, what does the R stand for?",
     "Reduce", ["Reconnoiter", "Reinforce", "Report"]),
    ("obstacles", "Which tactical obstacle effect is intended to stop an attacker along a specific avenue of approach?",
     "Block", ["Disrupt", "Turn", "Fix"]),

    ("fires", "What is the first element of a call for fire?",
     "Observer identification", ["Target location", "Warning order", "Target description"]),
    ("fires", "How many elements does a standard call for fire contain?", "Six", ["Three", "Four", "Nine"]),
    ("fires", "Which of the following is a method of target location in a call for fire?", "Polar", ["Radial", "Lateral", "Resection"]),
    ("fires", "In a polar mission, the direction and distance to the target are given from which point?",
     "The observer's position", ["The firing unit's position", "A known point", "The nearest friendly unit"]),
    ("fires", "For mortar and field artillery fires, a target within what distance of friendly troops is announced as danger close?",
     "600 meters", ["200 meters", "1,000 meters", "2,000 meters"]),
    ("fires", "In a close air support nine-line brief, what does line 8 give?",
     "Location of friendly forces", ["Target elevation", "Egress direction", "Type of mark"]),
    ("fires", "In a close air support nine-line brief, what does line 6 give?",
     "Target location", ["Target description", "Heading", "Distance"]),
    ("fires", "Under which type of terminal attack control must the controller visually acquire both the attacking aircraft and the target for each attack?",
     "Type 1", ["Type 2", "Type 3", "Type 4"]),
    ("fires", "Machine gun fire in which the long axis of the beaten zone coincides with the long axis of the target is called what?",
     "Enfilade fire", ["Plunging fire", "Oblique fire", "Frontal fire"]),

    ("land_navigation", "On a military topographic map, what do brown or red-brown lines and symbols show?",
     "Relief and elevation, such as contour lines", ["Water features", "Vegetation", "Man-made features"]),
    ("land_navigation", "On a military topographic map, which color shows water features?", "Blue", ["Green", "Black", "Brown"]),
    ("land_navigation", "How many mils are in a full circle on a United States military compass?", "6,400", ["3,600", "6,000", "6,283"]),
    ("land_navigation", "What is the back azimuth of an azimuth of 70 degrees?",
     "250 degrees", ["110 degrees", "160 degrees", "290 degrees"]),
    ("land_navigation", "To what precision does a six-digit grid coordinate locate a point?",
     "Within 100 meters", ["Within 1,000 meters", "Within 10 meters", "Within 1 meter"]),
    ("land_navigation", "To what precision does an eight-digit grid coordinate locate a point?",
     "Within 10 meters", ["Within 1,000 meters", "Within 100 meters", "Within 1 meter"]),
    ("land_navigation", "What is the rule for reading a military grid coordinate from a map?",
     "Read right, then up", ["Read up, then right", "Read left, then down", "Read down, then left"]),
    ("land_navigation", "On a 1:50,000 scale map, what ground distance does 2 centimeters represent?",
     "1,000 meters", ["500 meters", "2,000 meters", "5,000 meters"]),
    ("land_navigation", "Which of the following is one of the five major terrain features?", "Saddle", ["Draw", "Spur", "Cliff"]),
    ("land_navigation", "What does the contour interval of a map state?",
     "The vertical distance between adjacent contour lines",
     ["The horizontal distance between grid lines", "The angle between grid north and magnetic north", "The scale of the map"]),
    ("land_navigation", "At a distance of 1,000 meters, one mil subtends approximately what width?",
     "1 meter", ["1 centimeter", "10 meters", "100 meters"]),

    ("medical", "What does line 1 of the nine-line medical evacuation request give?",
     "Location of the pickup site", ["Number of patients by precedence", "Radio frequency and call sign", "Method of marking the pickup site"]),
    ("medical", "What does line 3 of the nine-line medical evacuation request give?",
     "Number of patients by precedence", ["Special equipment required", "Number of patients by type", "Patient nationality and status"]),
    ("medical", "In the casualty assessment sequence MARCH, what does the M stand for?",
     "Massive hemorrhage", ["Mental status", "Movement", "Medication"]),
    ("medical", "Which is the first phase of tactical combat casualty care?",
     "Care under fire", ["Tactical field care", "Tactical evacuation care", "Prolonged field care"]),
    ("medical", "Which of the following is a medical evacuation precedence category?", "Priority", ["Expectant", "Delayed", "Minimal"]),
    ("medical", "In triage, which category is given to a casualty whose wounds are so extensive that survival is unlikely even with the best available care?",
     "Expectant", ["Immediate", "Delayed", "Minimal"]),
    ("medical", "During care under fire, what is the preferred means of controlling life-threatening bleeding from an arm or a leg?",
     "A tourniquet", ["A pressure dressing", "Elevation of the limb", "A hemostatic gauze pack"]),

    ("weapons", "What caliber of ammunition does the M240B machine gun fire?", "7.62 mm", ["5.56 mm", ".50 caliber", "9 mm"]),
    ("weapons", "What caliber is the M2 heavy machine gun?", ".50 caliber", ["7.62 mm", "5.56 mm", "40 mm"]),
    ("weapons", "In the immediate action drill SPORTS for the M4 carbine, what is the first action?",
     "Slap upward on the magazine", ["Squeeze the trigger", "Pull the charging handle to the rear", "Tap the forward assist"]),

    ("sustainment", "Which class of supply is ammunition?", "Class V", ["Class I", "Class III", "Class IX"]),
    ("sustainment", "Which class of supply is petroleum, oils and lubricants?", "Class III", ["Class II", "Class IV", "Class VII"]),
    ("sustainment", "Which class of supply is medical materiel?", "Class VIII", ["Class V", "Class VI", "Class X"]),
    ("sustainment", "Which class of supply is subsistence, such as rations?", "Class I", ["Class II", "Class IV", "Class IX"]),
    ("sustainment", "Which battalion staff section is responsible for logistics?", "S-4", ["S-1", "S-2", "S-3"]),

    ("intel", "Which battalion staff section is responsible for intelligence?", "S-2", ["S-1", "S-3", "S-6"]),
    ("intel", "Intelligence derived from intercepted communications and electronic emissions is known as what?",
     "Signals intelligence", ["Human intelligence", "Geospatial intelligence", "Open-source intelligence"]),
    ("intel", "How many steps are in intelligence preparation of the battlefield?", "Four", ["Three", "Six", "Eight"]),
    ("intel", "What is the first step of intelligence preparation of the battlefield?",
     "Define the operational environment",
     ["Evaluate the threat", "Determine threat courses of action", "Describe environmental effects on operations"]),

    ("cbrn_defense", "At which mission-oriented protective posture level is all protective equipment worn, including the mask and the gloves?",
     "MOPP 4", ["MOPP 1", "MOPP 2", "MOPP 3"]),
    ("cbrn_defense", "Which report is the observer's initial report of a chemical, biological, radiological or nuclear attack?",
     "CBRN 1 report", ["CBRN 3 report", "CBRN 4 report", "CBRN 5 report"]),

    ("ew_signal", "Jamming an enemy radio network is an example of which division of electronic warfare?",
     "Electronic attack", ["Electronic protection", "Electronic warfare support", "Emission control"]),
    ("ew_signal", "Which radio proword means that a transmission is finished and no reply is expected?",
     "OUT", ["OVER", "ROGER", "WILCO"]),
    ("ew_signal", "Which radio proword means that the message was received and will be complied with?",
     "WILCO", ["ROGER", "OVER", "SAY AGAIN"]),
    ("ew_signal", "In the phonetic alphabet used on military radio, which word stands for the letter J?",
     "Juliett", ["Jupiter", "Jack", "Jig"]),

    ("air_defense", "Under which weapons control status may air defense weapons fire only at targets positively identified as hostile?",
     "Weapons tight", ["Weapons free", "Weapons hold", "Weapons safe"]),
    ("air_defense", "Under which weapons control status may air defense weapons fire only in self-defense or on a formal order?",
     "Weapons hold", ["Weapons free", "Weapons tight", "Weapons ready"]),
    ("air_defense", "Which air defense warning means that an attack by hostile aircraft or missiles is imminent or in progress?",
     "Red", ["Yellow", "White", "Green"]),

    ("naval", "On a ship, which side is starboard for a person facing the bow?",
     "The right side", ["The left side", "The front", "The rear"]),
    ("naval", "A speed of one knot equals what?",
     "One nautical mile per hour", ["One statute mile per hour", "One kilometer per hour", "One meter per second"]),

    ("conduct", "Under the Code of Conduct, which information is a prisoner of war required to give?",
     "Name, rank, service number and date of birth", ["Name, rank and unit", "Name, unit and mission", "Name, rank and home address"]),
    ("conduct", "How many articles are in the Code of Conduct for members of the United States armed forces?",
     "Six", ["Four", "Eight", "Ten"]),
    ("conduct", "Which law of war principle requires the parties to tell combatants from civilians and military objectives from civilian objects?",
     "Distinction", ["Proportionality", "Military necessity", "Humanity"]),
    ("conduct", "Which law of war principle prohibits an attack expected to cause incidental civilian harm that is excessive in relation to the military advantage anticipated?",
     "Proportionality", ["Distinction", "Honor", "Military necessity"]),
    ("conduct", "In handling enemy prisoners of war at the point of capture, which of the following is one of the five S's?",
     "Segregate", ["Survey", "Subdue", "Screen"]),
]


def build():
    rng = random.Random(SEED)
    rows = []
    for i, (cat, question, key, others) in enumerate(QUESTIONS, 1):
        assert len(others) == 3 and key not in others and len(set(others)) == 3, question
        at = rng.randrange(4)
        choices = others[:at] + [key] + others[at:]
        rows.append({"id": f"k{i:02d}", "cat": cat, "question": question, "choices": choices, "answer": "ABCD"[at]})
    assert len({r["question"] for r in rows}) == len(rows)
    return rows


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "domain_knowledge.jsonl"
    rows = build()
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    keyed = {x: sum(r["answer"] == x for r in rows) for x in "ABCD"}
    print(f"{len(rows)} questions -> {out.name}, keyed letters {keyed}")
