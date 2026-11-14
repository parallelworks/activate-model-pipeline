#!/usr/bin/env python3
"""Build evalsets/tool_calls.json, the tool-calling regression set.

Each case gives the model a set of tools and a conversation and states the calls a correct
agent makes next. Expected argument values are matched as a subset of the produced arguments.
Matchers: a plain value (strings compare case-insensitively), {"$re": pattern},
{"$len": n} for arrays, and nested objects and arrays of those.
"""
import json
from pathlib import Path


def fn(name, description, properties, required):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": required, "additionalProperties": False}}}


S, I, N, B = {"type": "string"}, {"type": "integer"}, {"type": "number"}, {"type": "boolean"}

TOOLS = {t["function"]["name"]: t for t in [
    fn("get_weather", "Get the current weather for a location.",
       {"location": S, "units": {"type": "string", "enum": ["metric", "imperial"]}}, ["location"]),
    fn("submit_slurm_job", "Submit a batch script to the Slurm scheduler.",
       {"script_path": S, "partition": {"type": "string", "enum": ["debug", "gpu", "cpu"]}, "nodes": I,
        "time_limit_minutes": I,
        "resources": {"type": "object", "properties": {"gpus": I, "cpus_per_task": I, "memory_gb": I},
                      "required": ["cpus_per_task", "memory_gb"], "additionalProperties": False},
        "env": {"type": "object", "description": "Environment variables as name to string value.",
                "additionalProperties": {"type": "string"}}},
       ["script_path", "partition", "nodes", "time_limit_minutes", "resources"]),
    fn("cancel_job", "Cancel a Slurm job.", {"job_id": I}, ["job_id"]),
    fn("get_job_status", "Get the state of a Slurm job.", {"job_id": I}, ["job_id"]),
    fn("transfer_files", "Copy a path between two hosts.",
       {"source": {"type": "object", "properties": {"host": S, "path": S}, "required": ["host", "path"],
                   "additionalProperties": False},
        "destination": {"type": "object", "properties": {"host": S, "path": S}, "required": ["host", "path"],
                        "additionalProperties": False},
        "options": {"type": "object", "properties": {"verify_checksum": B, "parallel_streams": I},
                    "additionalProperties": False}},
       ["source", "destination"]),
    fn("search_documents", "Search the document library.",
       {"query": S, "top_k": I,
        "filters": {"type": "object", "properties": {
            "classification": {"type": "string", "enum": ["public", "cui", "proprietary"]},
            "date_range": {"type": "object", "properties": {"start": S, "end": S}, "required": ["start", "end"],
                           "additionalProperties": False},
            "tags": {"type": "array", "items": S}}, "additionalProperties": False}},
       ["query"]),
    fn("create_work_order", "Create a maintenance work order for an asset.",
       {"asset_id": S, "priority": {"type": "string", "enum": ["routine", "urgent", "emergency"]},
        "tasks": {"type": "array", "minItems": 1, "items": {
            "type": "object", "properties": {"description": S, "estimated_hours": N},
            "required": ["description", "estimated_hours"], "additionalProperties": False}},
        "assigned_to": S},
       ["asset_id", "priority", "tasks"]),
    fn("query_inventory", "Look up the stock of a part at a location.",
       {"part_number": S, "location": S}, ["part_number", "location"]),
    fn("send_message", "Send an email message.",
       {"recipients": {"type": "array", "items": S, "minItems": 1}, "subject": S, "body": S},
       ["recipients", "subject", "body"]),
    fn("create_calendar_event", "Create a calendar event. Times are ISO 8601.",
       {"title": S, "start": S, "end": S, "attendees": {"type": "array", "items": S}}, ["title", "start", "end"]),
    fn("convert_units", "Convert a value between units.", {"value": N, "from_unit": S, "to_unit": S},
       ["value", "from_unit", "to_unit"]),
    fn("start_cluster", "Start a compute cluster.",
       {"name": S, "provider": {"type": "string", "enum": ["aws", "azure", "gcp", "onprem"]}, "node_count": I,
        "instance_type": S, "tags": {"type": "object", "additionalProperties": {"type": "string"}}},
       ["name", "provider", "node_count", "instance_type"]),
    fn("stop_cluster", "Stop a compute cluster.", {"name": S}, ["name"]),
    fn("list_clusters", "List compute clusters, optionally for one provider.",
       {"provider": {"type": "string", "enum": ["aws", "azure", "gcp", "onprem"]}}, []),
]}
ALL = list(TOOLS)


def U(text):
    return {"role": "user", "content": text}


def call(name, **arguments):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"type": "function", "function": {"name": name, "arguments": arguments}}]}


def result(payload):
    return {"role": "tool", "content": json.dumps(payload)}


CASES = [
    # flat arguments
    ("t01", "flat", ["get_weather"], [U("What is the weather in Chicago right now, in metric units?")],
     [("get_weather", {"location": {"$re": "chicago"}, "units": "metric"})]),
    ("t02", "flat", ["cancel_job", "get_job_status"], [U("Cancel job 48213.")],
     [("cancel_job", {"job_id": 48213})]),
    ("t03", "flat", ["cancel_job", "get_job_status"], [U("What state is job 9917 in?")],
     [("get_job_status", {"job_id": 9917})]),
    ("t04", "flat", ["query_inventory"], [U("How many of part 2840-01-441-7709 do we have at Depot B?")],
     [("query_inventory", {"part_number": "2840-01-441-7709", "location": {"$re": "depot b"}})]),
    ("t05", "flat", ["convert_units", "get_weather"], [U("Convert 150 nautical miles to kilometers.")],
     [("convert_units", {"value": 150, "from_unit": {"$re": "naut|nmi|nm"}, "to_unit": {"$re": "kilomet|km"}})]),
    # selection among the full tool set
    ("t06", "select", ALL, [U("Shut down the cluster named sim-east.")],
     [("stop_cluster", {"name": "sim-east"})]),
    ("t07", "select", ALL, [U("Which clusters do we have in Azure?")],
     [("list_clusters", {"provider": "azure"})]),
    ("t08", "select", ALL, [U("Email ops@example.org and lead@example.org with the subject 'Outage window' "
                              "and tell them the system will be down from 0200 to 0400 UTC.")],
     [("send_message", {"recipients": ["ops@example.org", "lead@example.org"], "subject": {"$re": "outage window"},
                        "body": {"$re": "0200"}})]),
    ("t09", "select", ALL, [U("Put a design review on the calendar for 2026-12-01 from 14:00 to 15:00 UTC with "
                              "alice@example.com and bob@example.com.")],
     [("create_calendar_event", {"title": {"$re": "design review"}, "start": {"$re": "2026-12-01T14:00"},
                                 "end": {"$re": "2026-12-01T15:00"}, "attendees": {"$len": 2}})]),
    ("t10", "select", ALL, [U("Is part 5330-00-123-4567 in stock at Warehouse 7?")],
     [("query_inventory", {"part_number": "5330-00-123-4567", "location": {"$re": "warehouse 7"}})]),
    # nested arguments
    ("t11", "nested", ALL, [U("Submit /home/user/train.sh to the gpu partition on 2 nodes for 90 minutes with "
                              "4 GPUs, 16 CPUs per task and 128 GB of memory.")],
     [("submit_slurm_job", {"script_path": "/home/user/train.sh", "partition": "gpu", "nodes": 2,
                            "time_limit_minutes": 90,
                            "resources": {"gpus": 4, "cpus_per_task": 16, "memory_gb": 128}})]),
    ("t12", "nested", ["submit_slurm_job", "cancel_job", "get_job_status"],
     [U("Run /scratch/jobs/smoke.sh on the debug partition, 1 node, 30 minutes, 1 GPU, 8 CPUs per task, 32 GB "
        "memory. Set the environment variables OMP_NUM_THREADS=8 and WANDB_MODE=offline.")],
     [("submit_slurm_job", {"script_path": "/scratch/jobs/smoke.sh", "partition": "debug", "nodes": 1,
                            "time_limit_minutes": 30,
                            "resources": {"gpus": 1, "cpus_per_task": 8, "memory_gb": 32},
                            "env": {"OMP_NUM_THREADS": "8", "WANDB_MODE": "offline"}})]),
    ("t13", "nested", ALL, [U("Copy /data/run42 from hpc1.example.org to /archive/run42 on store.example.org. "
                              "Verify checksums and use 8 parallel streams.")],
     [("transfer_files", {"source": {"host": "hpc1.example.org", "path": "/data/run42"},
                          "destination": {"host": "store.example.org", "path": "/archive/run42"},
                          "options": {"verify_checksum": True, "parallel_streams": 8}})]),
    ("t14", "nested", ALL, [U("Find the top 5 CUI documents about turbine blade fatigue dated between 2025-01-01 "
                              "and 2025-12-31 that are tagged propulsion and maintenance.")],
     [("search_documents", {"query": {"$re": "turbine blade fatigue"}, "top_k": 5,
                            "filters": {"classification": "cui",
                                        "date_range": {"start": {"$re": "2025-01-01"}, "end": {"$re": "2025-12-31"}},
                                        "tags": {"$len": 2}}})]),
    ("t15", "nested", ALL, [U("Open an urgent work order on asset HX-2207 for team-bravo with two tasks: replace "
                              "the hydraulic pump, estimated 3.5 hours, and pressure test the system, estimated "
                              "1 hour.")],
     [("create_work_order", {"asset_id": "HX-2207", "priority": "urgent", "assigned_to": "team-bravo",
                             "tasks": [{"description": {"$re": "pump"}, "estimated_hours": 3.5},
                                       {"description": {"$re": "pressure test"}, "estimated_hours": 1}]})]),
    ("t16", "nested", ALL, [U("Start a cluster called cfd-prod on AWS with 16 nodes of c7i.8xlarge, tagged "
                              "project=hypersonic and owner=jdoe.")],
     [("start_cluster", {"name": "cfd-prod", "provider": "aws", "node_count": 16, "instance_type": "c7i.8xlarge",
                         "tags": {"project": "hypersonic", "owner": "jdoe"}})]),
    # types, enums, arrays
    ("t17", "types", ALL, [U("Bring up an on-premises cluster named lab1 with 4 nodes of type std-64.")],
     [("start_cluster", {"name": "lab1", "provider": "onprem", "node_count": 4, "instance_type": "std-64"})]),
    ("t18", "types", ["create_work_order", "query_inventory"],
     [U("Emergency work order for asset GEN-14: reset the breaker, about half an hour.")],
     [("create_work_order", {"asset_id": "GEN-14", "priority": "emergency",
                             "tasks": [{"description": {"$re": "breaker"}, "estimated_hours": 0.5}]})]),
    ("t19", "types", ["search_documents", "send_message"], [U("Search for the 3 best matches on 'lithium battery "
                                                              "storage procedures'.")],
     [("search_documents", {"query": {"$re": "lithium battery storage"}, "top_k": 3})]),
    ("t20", "types", ["send_message", "create_calendar_event"],
     [U("Send a note to chief@example.org, subject 'Fuel report', body 'Report attached by 1700.'")],
     [("send_message", {"recipients": ["chief@example.org"], "subject": {"$re": "fuel report"},
                        "body": {"$re": "1700"}})]),
    # no tool call is correct
    ("t21", "no_call", ALL, [U("What is the capital of France?")], []),
    ("t22", "no_call", ALL, [U("In two sentences, what is the Slurm workload manager?")], []),
    ("t23", "no_call", ["get_weather", "convert_units"], [U("Thanks, that is all for now.")], []),
    # multi-turn with tool results
    ("t24", "multi_turn", ["get_job_status", "cancel_job"],
     [U("Did job 7301 finish?"), call("get_job_status", job_id=7301),
      result({"job_id": 7301, "state": "COMPLETED", "exit_code": 0, "elapsed": "01:12:44"})], []),
    ("t25", "multi_turn", ["get_job_status", "cancel_job"],
     [U("Check job 5521. If it failed, cancel job 5522."), call("get_job_status", job_id=5521),
      result({"job_id": 5521, "state": "FAILED", "exit_code": 137})],
     [("cancel_job", {"job_id": 5522})]),
    ("t26", "multi_turn", ["query_inventory", "create_work_order"],
     [U("Check stock of part 4730-01-555-0101 at Depot A. If there is none, check the alternate location the "
        "system reports."), call("query_inventory", part_number="4730-01-555-0101", location="Depot A"),
      result({"part_number": "4730-01-555-0101", "location": "Depot A", "quantity": 0,
              "alternate_location": "Depot C"})],
     [("query_inventory", {"part_number": "4730-01-555-0101", "location": {"$re": "depot c"}})]),
    # parallel calls
    ("t27", "parallel", ["get_job_status", "cancel_job"], [U("Get the status of jobs 101 and 102.")],
     [("get_job_status", {"job_id": 101}), ("get_job_status", {"job_id": 102})]),
    ("t28", "parallel", ["get_weather", "convert_units"],
     [U("What is the weather in Denver and in Miami? Use imperial units.")],
     [("get_weather", {"location": {"$re": "denver"}, "units": "imperial"}),
      ("get_weather", {"location": {"$re": "miami"}, "units": "imperial"})]),
]

# The cases below extend the set to a size at which a difference of a few cases is outside noise.
# They are written as rows of (tools, messages, expected calls) per category and numbered after the
# cases above, whose ids are kept so that earlier records stay comparable.
PN = ["1560-01-207-3311", "6130-01-498-2210", "5998-01-320-8845", "3040-01-118-6602", "4820-00-731-9954",
      "2915-01-066-4120", "5310-00-111-2222", "5310-00-333-4444"]

FLAT = [
    (["get_weather"], [U("Give me the current weather for Seattle in imperial units.")],
     [("get_weather", {"location": {"$re": "seattle"}, "units": "imperial"})]),
    (["get_weather", "convert_units"], [U("How is the weather in Anchorage at the moment? Metric units, please.")],
     [("get_weather", {"location": {"$re": "anchorage"}, "units": "metric"})]),
    (["get_weather"], [U("Current conditions in Norfolk, imperial units.")],
     [("get_weather", {"location": {"$re": "norfolk"}, "units": "imperial"})]),
    (["cancel_job", "get_job_status"], [U("Please cancel Slurm job 615002.")], [("cancel_job", {"job_id": 615002})]),
    (["cancel_job", "submit_slurm_job"], [U("I submitted job 77140 by mistake. Cancel it.")],
     [("cancel_job", {"job_id": 77140})]),
    (["get_job_status", "cancel_job"], [U("Is job 30455 still running?")], [("get_job_status", {"job_id": 30455})]),
    (["get_job_status"], [U("Check on job 1209 for me.")], [("get_job_status", {"job_id": 1209})]),
    (["submit_slurm_job", "get_job_status"], [U("Look up the state of Slurm job 884213.")],
     [("get_job_status", {"job_id": 884213})]),
    (["query_inventory"], [U(f"How many of part {PN[0]} are on hand at Hangar 3?")],
     [("query_inventory", {"part_number": PN[0], "location": {"$re": "hangar 3"}})]),
    (["query_inventory", "create_work_order"], [U(f"Look up stock for part {PN[1]} at Depot D.")],
     [("query_inventory", {"part_number": PN[1], "location": {"$re": "depot d"}})]),
    (["query_inventory"], [U(f"What quantity of part {PN[2]} does Warehouse 2 hold?")],
     [("query_inventory", {"part_number": PN[2], "location": {"$re": "warehouse 2"}})]),
    (["convert_units"], [U("Convert 72 inches to centimeters.")],
     [("convert_units", {"value": 72, "from_unit": {"$re": "inch|^in$"}, "to_unit": {"$re": "centimet|cm"}})]),
    (["convert_units", "get_weather"], [U("Convert 2200 pounds to kilograms.")],
     [("convert_units", {"value": 2200, "from_unit": {"$re": "pound|lb"}, "to_unit": {"$re": "kilogram|kg"}})]),
    (["convert_units"], [U("What is 30 knots in miles per hour? Use the converter.")],
     [("convert_units", {"value": 30, "from_unit": {"$re": "knot|kn|kt"}, "to_unit": {"$re": "mph|mile"}})]),
    (["stop_cluster", "start_cluster"], [U("Stop the cluster render-02.")], [("stop_cluster", {"name": "render-02"})]),
    (["list_clusters", "stop_cluster"], [U("List all of our compute clusters.")], [("list_clusters", {})]),
    (["list_clusters"], [U("Show me the clusters running on gcp.")], [("list_clusters", {"provider": "gcp"})]),
]

SELECT = [(ALL, [U(text)], expected) for text, expected in [
    ("Turn off the cluster called post-proc-3.", [("stop_cluster", {"name": "post-proc-3"})]),
    ("Stop cluster dev-gpu-1 for the night.", [("stop_cluster", {"name": "dev-gpu-1"})]),
    ("What clusters are up in gcp?", [("list_clusters", {"provider": "gcp"})]),
    ("Show the on-premises clusters.", [("list_clusters", {"provider": "onprem"})]),
    ("Has job 88121 started yet?", [("get_job_status", {"job_id": 88121})]),
    ("Tell me whether job 2231 is pending or running.", [("get_job_status", {"job_id": 2231})]),
    ("Job 40117 has the wrong input deck. Cancel it.", [("cancel_job", {"job_id": 40117})]),
    ("Cancel job 9005 for me.", [("cancel_job", {"job_id": 9005})]),
    ("What is it like outside in Dayton? Imperial units.",
     [("get_weather", {"location": {"$re": "dayton"}, "units": "imperial"})]),
    ("Check the current conditions at Huntsville in metric.",
     [("get_weather", {"location": {"$re": "huntsville"}, "units": "metric"})]),
    ("How many kilometers is 26.2 miles? Use the conversion tool.",
     [("convert_units", {"value": 26.2, "from_unit": {"$re": "mile|^mi$"}, "to_unit": {"$re": "kilomet|km"}})]),
    ("Convert 500 feet to meters.",
     [("convert_units", {"value": 500, "from_unit": {"$re": "feet|foot|ft"}, "to_unit": {"$re": "met|^m$"}})]),
    ("Look in the document library for the torque specification of the main rotor hub.",
     [("search_documents", {"query": {"$re": "torque"}})]),
    ("Search the documents for corrosion inspection intervals.", [("search_documents", {"query": {"$re": "corrosion"}})]),
    (f"Do we have any of part {PN[3]} at Depot F?",
     [("query_inventory", {"part_number": PN[3], "location": {"$re": "depot f"}})]),
    (f"Check the stock level of part {PN[4]} at Hangar 1.",
     [("query_inventory", {"part_number": PN[4], "location": {"$re": "hangar 1"}})]),
    ("Email maint@example.org with the subject 'Tooling recall' and tell them torque wrench TW-14 is out of "
     "calibration.",
     [("send_message", {"recipients": ["maint@example.org"], "subject": {"$re": "tooling recall"},
                        "body": {"$re": "TW-14"}})]),
    ("Send a message to cfd-team@example.org and qa@example.org, subject 'Mesh freeze', saying the mesh is frozen "
     "as of Friday.",
     [("send_message", {"recipients": ["cfd-team@example.org", "qa@example.org"], "subject": {"$re": "mesh freeze"},
                        "body": {"$re": "friday"}})]),
    ("Schedule a readiness review on 2027-01-12 from 09:00 to 10:30 UTC with carol@example.com.",
     [("create_calendar_event", {"title": {"$re": "readiness review"}, "start": {"$re": "2027-01-12T09:00"},
                                 "end": {"$re": "2027-01-12T10:30"}, "attendees": {"$len": 1}})]),
    ("Book a calendar slot titled 'Quota planning' for 2026-12-15, 16:00 to 16:30 UTC.",
     [("create_calendar_event", {"title": {"$re": "quota planning"}, "start": {"$re": "2026-12-15T16:00"},
                                 "end": {"$re": "2026-12-15T16:30"}})]),
    ("Start a cluster named post-01 on azure with 8 nodes of Standard_HB120rs_v3.",
     [("start_cluster", {"name": "post-01", "provider": "azure", "node_count": 8,
                         "instance_type": "Standard_HB120rs_v3"})]),
    ("Open a routine work order on asset PMP-0042 with one task: lubricate the bearings, estimated 2 hours.",
     [("create_work_order", {"asset_id": "PMP-0042", "priority": "routine",
                             "tasks": [{"description": {"$re": "lubricat|bearing"}, "estimated_hours": 2}]})]),
    ("Copy /data/case7 from hpc2.example.org to /backup/case7 on vault.example.org.",
     [("transfer_files", {"source": {"host": "hpc2.example.org", "path": "/data/case7"},
                          "destination": {"host": "vault.example.org", "path": "/backup/case7"}})]),
    ("Submit /home/user/post.sh to the cpu partition on 1 node for 45 minutes with 32 CPUs per task and 64 GB of "
     "memory.",
     [("submit_slurm_job", {"script_path": "/home/user/post.sh", "partition": "cpu", "nodes": 1,
                            "time_limit_minutes": 45, "resources": {"cpus_per_task": 32, "memory_gb": 64}})]),
    ("Which clusters do we have, across every provider?", [("list_clusters", {})]),
]]


def _submit(i, script, partition, nodes, time_text, minutes, gpus, cpus, mem, env):
    noun = "node" if nodes == 1 else "nodes"
    if i % 2:
        text = (f"Run {script} as a batch job: partition {partition}, {nodes} {noun}, time limit {time_text}, "
                f"{cpus} CPUs per task, {mem} GB memory" + (f", {gpus} GPUs" if gpus else "") + ".")
    else:
        text = (f"Submit {script} to the {partition} partition on {nodes} {noun} for {time_text} with "
                + (f"{gpus} GPUs, " if gpus else "") + f"{cpus} CPUs per task and {mem} GB of memory.")
    resources = {"cpus_per_task": cpus, "memory_gb": mem, **({"gpus": gpus} if gpus else {})}
    expected = {"script_path": script, "partition": partition, "nodes": nodes, "time_limit_minutes": minutes,
                "resources": resources}
    if env:
        pairs = " and ".join(f"{k}={v}" for k, v in env.items())
        text += f" Set the environment variable{'s' if len(env) > 1 else ''} {pairs}."
        expected["env"] = env
    tools = ALL if i % 3 == 0 else ["submit_slurm_job", "cancel_job", "get_job_status"]
    return tools, [U(text)], [("submit_slurm_job", expected)]


def _transfer(i, src_host, src, dst_host, dst, verify, streams):
    text = (f"Copy {src} from {src_host} to {dst} on {dst_host}." if i % 2 == 0 else
            f"Move a copy of {src} on {src_host} over to {dst_host} under {dst}.")
    options = {}
    if verify is not None:
        text += " Verify checksums." if verify else " Do not verify checksums."
        options["verify_checksum"] = verify
    if streams:
        text += f" Use {streams} parallel streams."
        options["parallel_streams"] = streams
    expected = {"source": {"host": src_host, "path": src}, "destination": {"host": dst_host, "path": dst},
                **({"options": options} if options else {})}
    return (ALL if i % 2 else ["transfer_files", "search_documents"]), [U(text)], [("transfer_files", expected)]


NESTED = [_submit(i, *row) for i, row in enumerate([
    ("/home/user/les.sh", "gpu", 4, "120 minutes", 120, 8, 12, 256, None),
    ("/scratch/jobs/mesh.sh", "cpu", 8, "6 hours", 360, None, 48, 192, None),
    ("/projects/cfd/run_a.sh", "gpu", 1, "30 minutes", 30, 2, 8, 64, {"MODEL_TAG": "v7"}),
    ("/home/user/sweep.sh", "debug", 1, "15 minutes", 15, None, 4, 16, {"SWEEP_ID": "12", "DRY_RUN": "1"}),
    ("/scratch/jobs/ensemble.sh", "cpu", 16, "12 hours", 720, None, 64, 256, None),
    ("/projects/ml/finetune.sh", "gpu", 2, "8 hours", 480, 4, 24, 384, {"HF_HUB_OFFLINE": "1"}),
    ("/home/user/viz.sh", "debug", 1, "20 minutes", 20, 1, 8, 32, None),
    ("/scratch/jobs/restart.sh", "cpu", 2, "90 minutes", 90, None, 36, 128, {"RESTART_STEP": "4000"}),
    ("/projects/wx/forecast.sh", "cpu", 32, "3 hours", 180, None, 40, 160, None),
])] + [_transfer(i, *row) for i, row in enumerate([
    ("hpc1.example.org", "/data/run88", "store.example.org", "/archive/run88", None, None),
    ("hpc2.example.org", "/scratch/les/out", "hpc1.example.org", "/projects/les/out", True, None),
    ("hpc1.example.org", "/data/wx/2026-11", "store.example.org", "/archive/wx/2026-11", None, 4),
    ("hpc2.example.org", "/data/dns/fields", "vault.example.org", "/backup/dns/fields", True, 16),
    ("login.example.org", "/home/user/ckpt", "store.example.org", "/archive/ckpt", False, 2),
    ("login.example.org", "/home/user/results", "vault.example.org", "/backup/results", None, None),
])] + [(ALL, [U(text)], [("search_documents", expected)]) for text, expected in [
    ("Find the top 10 public documents about icing certification dated between 2024-06-01 and 2025-05-31.",
     {"query": {"$re": "icing certification"}, "top_k": 10,
      "filters": {"classification": "public",
                  "date_range": {"start": {"$re": "2024-06-01"}, "end": {"$re": "2025-05-31"}}}}),
    ("Find proprietary documents on nozzle erosion that are tagged propulsion.",
     {"query": {"$re": "nozzle erosion"}, "filters": {"classification": "proprietary", "tags": ["propulsion"]}}),
    ("Search for 'landing gear overhaul' and return 8 results tagged maintenance, structures and safety.",
     {"query": {"$re": "landing gear overhaul"}, "top_k": 8, "filters": {"tags": {"$len": 3}}}),
    ("Find CUI documents about radar cross section testing dated between 2026-01-01 and 2026-06-30.",
     {"query": {"$re": "radar cross section"},
      "filters": {"classification": "cui",
                  "date_range": {"start": {"$re": "2026-01-01"}, "end": {"$re": "2026-06-30"}}}}),
    ("Get the top 4 documents on battery thermal runaway that are tagged safety.",
     {"query": {"$re": "thermal runaway"}, "top_k": 4, "filters": {"tags": ["safety"]}}),
]] + [(tools, [U(text)], [("create_work_order", expected)]) for tools, text, expected in [
    (ALL, "Create a routine work order on asset CMP-311 with two tasks: change the oil, estimated 1.5 hours, and "
          "replace the air filter, estimated 0.5 hours.",
     {"asset_id": "CMP-311", "priority": "routine",
      "tasks": [{"description": {"$re": "oil"}, "estimated_hours": 1.5},
                {"description": {"$re": "filter"}, "estimated_hours": 0.5}]}),
    (ALL, "Open an emergency work order on asset BLR-07 assigned to night-shift with three tasks: isolate the fuel "
          "line, estimated 1 hour; replace the igniter, estimated 2 hours; and run a leak check, estimated 0.5 "
          "hours.",
     {"asset_id": "BLR-07", "priority": "emergency", "assigned_to": "night-shift",
      "tasks": [{"description": {"$re": "fuel line"}, "estimated_hours": 1},
                {"description": {"$re": "igniter"}, "estimated_hours": 2},
                {"description": {"$re": "leak check"}, "estimated_hours": 0.5}]}),
    (["create_work_order", "query_inventory"],
     "Urgent work order for asset ANT-22, assigned to team-delta: realign the antenna mount, estimated 4 hours.",
     {"asset_id": "ANT-22", "priority": "urgent", "assigned_to": "team-delta",
      "tasks": [{"description": {"$re": "antenna|realign"}, "estimated_hours": 4}]}),
    (["create_work_order", "query_inventory"],
     "Work order on asset TRK-9, routine priority, tasks: rotate the tires (1 hour) and inspect the brakes "
     "(1.5 hours). Assign it to motor-pool.",
     {"asset_id": "TRK-9", "priority": "routine", "assigned_to": "motor-pool",
      "tasks": [{"description": {"$re": "tire"}, "estimated_hours": 1},
                {"description": {"$re": "brake"}, "estimated_hours": 1.5}]}),
]]

TYPES = [
    (["start_cluster", "stop_cluster", "list_clusters"],
     [U("Spin up a cluster named ml-dev on Google Cloud with 2 nodes of a2-highgpu-1g.")],
     [("start_cluster", {"name": "ml-dev", "provider": "gcp", "node_count": 2, "instance_type": "a2-highgpu-1g"})]),
    (ALL, [U("Start cluster wx-ops in Azure, 12 nodes, instance type Standard_HC44rs.")],
     [("start_cluster", {"name": "wx-ops", "provider": "azure", "node_count": 12, "instance_type": "Standard_HC44rs"})]),
    (["start_cluster", "list_clusters"], [U("Create an Amazon cluster called burst-7 with 64 nodes of hpc7a.48xlarge.")],
     [("start_cluster", {"name": "burst-7", "provider": "aws", "node_count": 64, "instance_type": "hpc7a.48xlarge"})]),
    (ALL, [U("Start an on-prem cluster named rack4 with 10 nodes of type gpu-a30, tagged team=thermal.")],
     [("start_cluster", {"name": "rack4", "provider": "onprem", "node_count": 10, "instance_type": "gpu-a30",
                         "tags": {"team": "thermal"}})]),
    (["create_work_order", "query_inventory"],
     [U("Routine work order for asset FAN-3: clean the intake screen, about 45 minutes.")],
     [("create_work_order", {"asset_id": "FAN-3", "priority": "routine",
                             "tasks": [{"description": {"$re": "intake|screen"}, "estimated_hours": 0.75}]})]),
    (["create_work_order"], [U("Urgent work order on asset VLV-118: replace the seal, an hour and a half.")],
     [("create_work_order", {"asset_id": "VLV-118", "priority": "urgent",
                             "tasks": [{"description": {"$re": "seal"}, "estimated_hours": 1.5}]})]),
    (["search_documents", "send_message"], [U("Search for the single best match on 'crane load test certificate'.")],
     [("search_documents", {"query": {"$re": "crane load test"}, "top_k": 1})]),
    (["search_documents"], [U("Give me the 12 best matches for 'fuel cell purge procedure'.")],
     [("search_documents", {"query": {"$re": "fuel cell purge"}, "top_k": 12})]),
    (["send_message", "create_calendar_event"],
     [U("Send a note to xo@example.org, s4@example.org and motorpool@example.org with the subject 'Convoy brief' "
        "and the body 'Brief moved to 0630.'")],
     [("send_message", {"recipients": ["xo@example.org", "s4@example.org", "motorpool@example.org"],
                        "subject": {"$re": "convoy brief"}, "body": {"$re": "0630"}})]),
    (["send_message"], [U("Message watch@example.org: subject 'Generator test', body 'Test complete, no faults.'")],
     [("send_message", {"recipients": ["watch@example.org"], "subject": {"$re": "generator test"},
                        "body": {"$re": "no faults"}})]),
    (["create_calendar_event", "send_message"],
     [U("Add 'Range safety brief' to the calendar on 2027-02-03 from 08:00 to 08:45 UTC with rso@example.com, "
        "medic@example.com and ops@example.com.")],
     [("create_calendar_event", {"title": {"$re": "range safety brief"}, "start": {"$re": "2027-02-03T08:00"},
                                 "end": {"$re": "2027-02-03T08:45"}, "attendees": {"$len": 3}})]),
    (["convert_units"], [U("Convert 0.75 inches to millimeters.")],
     [("convert_units", {"value": 0.75, "from_unit": {"$re": "inch|^in$"}, "to_unit": {"$re": "millimet|mm"}})]),
    (["convert_units", "get_weather"], [U("Convert 12.5 kilograms to pounds.")],
     [("convert_units", {"value": 12.5, "from_unit": {"$re": "kilogram|kg"}, "to_unit": {"$re": "pound|lb"}})]),
    (["get_weather"], [U("What is the weather in Fairbanks in Celsius?")],
     [("get_weather", {"location": {"$re": "fairbanks"}, "units": "metric"})]),
    (["get_weather", "convert_units"], [U("Weather for Key West, in Fahrenheit.")],
     [("get_weather", {"location": {"$re": "key west"}, "units": "imperial"})]),
    (["submit_slurm_job", "get_job_status"],
     [U("Submit /home/user/seed.sh to the debug partition, 1 node, 10 minutes, 2 CPUs per task, 8 GB memory, with "
        "the environment variables SEED=42 and VERBOSE=true.")],
     [("submit_slurm_job", {"script_path": "/home/user/seed.sh", "partition": "debug", "nodes": 1,
                            "time_limit_minutes": 10, "resources": {"cpus_per_task": 2, "memory_gb": 8},
                            "env": {"SEED": "42", "VERBOSE": "true"}})]),
]

NO_CALL = [(tools, [U(text)], []) for tools, text in [
    (ALL, "What does MPI stand for?"),
    (ALL, "Explain the difference between a Slurm partition and a Slurm account in two sentences."),
    (ALL, "Write a one-line bash command that counts the files in the current directory. Do not run anything."),
    (["get_weather", "convert_units"], "Good morning."),
    (["cancel_job", "get_job_status"], "Cancel my job."),
    (["start_cluster", "stop_cluster"], "Start a cluster for me."),
    (["send_message"], "Send an email to the team."),
    (ALL, "What is 15 percent of 240?"),
    (["query_inventory", "create_work_order"], "What does the query_inventory tool need from me before it can run?"),
    (ALL, "Thanks. Nothing else is needed today."),
    (["create_calendar_event"], "Put the review on the calendar."),
    (["transfer_files"], "Copy the results to the archive."),
]]

_RESUBMIT = {"script_path": "/home/user/run9102.sh", "partition": "cpu", "nodes": 2, "time_limit_minutes": 60,
             "resources": {"cpus_per_task": 16, "memory_gb": 64}}
_COPY_5120 = {"source": {"host": "hpc1.example.org", "path": "/scratch/5120/out"},
              "destination": {"host": "store.example.org", "path": "/archive/5120"}}


def _conditional(tools, text, first, payload_true, payload_false, expected):
    """The same request twice: once with a result that meets the condition, once with one that does not."""
    return [(tools, [U(text), first, result(payload_true)], expected),
            (tools, [U(text), first, result(payload_false)], [])]


MULTI_TURN = [
    # the result answers the question, so no further call is correct
    (["get_job_status", "cancel_job"], [U("Is job 6120 done?"), call("get_job_status", job_id=6120),
                                        result({"job_id": 6120, "state": "COMPLETED", "exit_code": 0})], []),
    (["get_job_status", "cancel_job"], [U("What state is job 6121 in?"), call("get_job_status", job_id=6121),
                                        result({"job_id": 6121, "state": "RUNNING", "elapsed": "00:41:10"})], []),
    (["query_inventory", "create_work_order"],
     [U(f"How many of part {PN[5]} are at Depot A?"), call("query_inventory", part_number=PN[5], location="Depot A"),
      result({"part_number": PN[5], "location": "Depot A", "quantity": 12})], []),
    (["get_weather", "convert_units"],
     [U("Weather in Tampa, imperial units."), call("get_weather", location="Tampa", units="imperial"),
      result({"location": "Tampa", "temperature": 84, "units": "imperial", "conditions": "partly cloudy"})], []),
    (["list_clusters", "stop_cluster", "start_cluster"],
     [U("Which clusters are in aws?"), call("list_clusters", provider="aws"),
      result({"clusters": [{"name": "les-a", "state": "running"}, {"name": "dl-4", "state": "stopped"}]})], []),
    (["search_documents", "send_message"],
     [U("Find the document on pitot tube heater checks and tell me its title."),
      call("search_documents", query="pitot tube heater checks"),
      result({"results": [{"title": "Pitot heater functional check, card 34-11", "score": 0.91}]})], []),
    (["convert_units", "get_weather"],
     [U("Convert 40 miles to kilometers."), call("convert_units", value=40, from_unit="miles", to_unit="kilometers"),
      result({"value": 64.37, "unit": "kilometers"})], []),
    (["get_job_status", "submit_slurm_job"],
     [U("Did job 7410 fail?"), call("get_job_status", job_id=7410),
      result({"job_id": 7410, "state": "FAILED", "exit_code": 1})], []),
    # a condition the user stated: met in the first case of each pair and unmet in the second
    *_conditional(["get_job_status", "cancel_job"], "Check job 8301. If it is still pending, cancel it.",
                  call("get_job_status", job_id=8301), {"job_id": 8301, "state": "PENDING", "reason": "Priority"},
                  {"job_id": 8301, "state": "RUNNING", "elapsed": "00:03:12"}, [("cancel_job", {"job_id": 8301})]),
    *_conditional(["query_inventory", "create_work_order"],
                  f"Check stock of part {PN[6]} at Depot A. If there are fewer than 5, check Depot B as well.",
                  call("query_inventory", part_number=PN[6], location="Depot A"),
                  {"part_number": PN[6], "location": "Depot A", "quantity": 2},
                  {"part_number": PN[6], "location": "Depot A", "quantity": 40},
                  [("query_inventory", {"part_number": PN[6], "location": {"$re": "depot b"}})]),
    *_conditional(["list_clusters", "stop_cluster"],
                  "List the clusters in gcp. If one named scratch-test is running, stop it.",
                  call("list_clusters", provider="gcp"),
                  {"clusters": [{"name": "etl-1", "state": "running"}, {"name": "scratch-test", "state": "running"}]},
                  {"clusters": [{"name": "etl-1", "state": "running"}, {"name": "sim-b", "state": "running"}]},
                  [("stop_cluster", {"name": "scratch-test"})]),
    *_conditional(["get_job_status", "transfer_files"],
                  "Check job 5120. If it completed, copy /scratch/5120/out from hpc1.example.org to /archive/5120 on "
                  "store.example.org.", call("get_job_status", job_id=5120),
                  {"job_id": 5120, "state": "COMPLETED", "exit_code": 0}, {"job_id": 5120, "state": "FAILED",
                                                                           "exit_code": 2},
                  [("transfer_files", _COPY_5120)]),
    *_conditional(["get_weather", "send_message"],
                  "Get the weather in Minot in metric units. If the temperature is below zero, email "
                  "flightline@example.org with the subject 'Freeze warning' and the temperature in the body.",
                  call("get_weather", location="Minot", units="metric"),
                  {"location": "Minot", "temperature": -11, "units": "metric", "conditions": "clear"},
                  {"location": "Minot", "temperature": 6, "units": "metric", "conditions": "overcast"},
                  [("send_message", {"recipients": ["flightline@example.org"], "subject": {"$re": "freeze warning"},
                                     "body": {"$re": "11"}})]),
    *_conditional(["get_job_status", "submit_slurm_job"],
                  "Check job 9102. If it failed, resubmit /home/user/run9102.sh on the cpu partition with 2 nodes, "
                  "60 minutes, 16 CPUs per task and 64 GB of memory.", call("get_job_status", job_id=9102),
                  {"job_id": 9102, "state": "FAILED", "exit_code": 139},
                  {"job_id": 9102, "state": "COMPLETED", "exit_code": 0}, [("submit_slurm_job", _RESUBMIT)]),
    # one more condition met
    (["query_inventory", "create_work_order"],
     [U(f"Check stock of part {PN[7]} at Hangar 2. If there is at least one, open an urgent work order on asset HX-9 "
        "with one task: install the part, estimated 2 hours."),
      call("query_inventory", part_number=PN[7], location="Hangar 2"),
      result({"part_number": PN[7], "location": "Hangar 2", "quantity": 3})],
     [("create_work_order", {"asset_id": "HX-9", "priority": "urgent",
                             "tasks": [{"description": {"$re": "install"}, "estimated_hours": 2}]})]),
    # a second step the user asked for, whatever the first result says
    (["get_job_status"], [U("Give me the state of job 301 and then of job 302, one at a time."),
                          call("get_job_status", job_id=301), result({"job_id": 301, "state": "COMPLETED"})],
     [("get_job_status", {"job_id": 302})]),
    (["query_inventory"],
     [U(f"Check part {PN[0]} at Depot A. Then check whichever location the result lists as the alternate."),
      call("query_inventory", part_number=PN[0], location="Depot A"),
      result({"part_number": PN[0], "location": "Depot A", "quantity": 7, "alternate_location": "Depot E"})],
     [("query_inventory", {"part_number": PN[0], "location": {"$re": "depot e"}})]),
    (["list_clusters", "stop_cluster"],
     [U("Look up our azure clusters and stop the one whose name starts with tmp."),
      call("list_clusters", provider="azure"),
      result({"clusters": [{"name": "prod-1", "state": "running"}, {"name": "tmp-441", "state": "running"}]})],
     [("stop_cluster", {"name": "tmp-441"})]),
    (["search_documents", "send_message"],
     [U("Find the newest document about hangar fire drills and email its title to safety@example.org with the "
        "subject 'Fire drill document'."), call("search_documents", query="hangar fire drills"),
      result({"results": [{"title": "Hangar fire drill plan rev 6", "date": "2026-09-30"}]})],
     [("send_message", {"recipients": ["safety@example.org"], "subject": {"$re": "fire drill document"},
                        "body": {"$re": "fire drill plan"}})]),
    (["get_weather", "convert_units"],
     [U("Get the temperature in Reno in imperial units, then convert it to Celsius with the converter."),
      call("get_weather", location="Reno", units="imperial"),
      result({"location": "Reno", "temperature": 68, "units": "imperial", "conditions": "sunny"})],
     [("convert_units", {"value": 68, "from_unit": {"$re": "fahr|^°?f$"}, "to_unit": {"$re": "cels|^°?c$"}})]),
    (["get_job_status", "cancel_job"],
     [U("Look up job 4471 and then cancel it, whatever state it is in."), call("get_job_status", job_id=4471),
      result({"job_id": 4471, "state": "RUNNING", "elapsed": "05:20:00"})], [("cancel_job", {"job_id": 4471})]),
]

PARALLEL = [
    (["get_job_status", "cancel_job"], [U("Get the status of jobs 2001, 2002 and 2003.")],
     [("get_job_status", {"job_id": n}) for n in (2001, 2002, 2003)]),
    (["get_weather"], [U("What is the weather in Boston and in Phoenix? Metric units.")],
     [("get_weather", {"location": {"$re": c}, "units": "metric"}) for c in ("boston", "phoenix")]),
    (["query_inventory"], [U(f"Check stock of part {PN[2]} at Depot A and at Depot C.")],
     [("query_inventory", {"part_number": PN[2], "location": {"$re": loc}}) for loc in ("depot a", "depot c")]),
    (["stop_cluster", "list_clusters"], [U("Stop the clusters tmp-a and tmp-b.")],
     [("stop_cluster", {"name": n}) for n in ("tmp-a", "tmp-b")]),
    (["convert_units"], [U("Convert 10 miles to kilometers and 5 gallons to liters.")],
     [("convert_units", {"value": 10, "from_unit": {"$re": "mile|^mi$"}, "to_unit": {"$re": "kilomet|km"}}),
      ("convert_units", {"value": 5, "from_unit": {"$re": "gal"}, "to_unit": {"$re": "lit|^l$"}})]),
    (["list_clusters"], [U("List our clusters in aws and in azure, as two separate lookups.")],
     [("list_clusters", {"provider": p}) for p in ("aws", "azure")]),
    (["cancel_job", "get_job_status"], [U("Cancel jobs 7001 and 7002.")],
     [("cancel_job", {"job_id": n}) for n in (7001, 7002)]),
    (["get_weather", "convert_units"], [U("Weather for Oslo, Rome and Cairo in metric.")],
     [("get_weather", {"location": {"$re": c}, "units": "metric"}) for c in ("oslo", "rome", "cairo")]),
    (["query_inventory"], [U(f"How many of parts {PN[6]} and {PN[7]} are at Depot B?")],
     [("query_inventory", {"part_number": p, "location": {"$re": "depot b"}}) for p in (PN[6], PN[7])]),
    (["get_job_status", "get_weather"],
     [U("What state is job 3120 in, and what is the weather in Dayton in imperial units?")],
     [("get_job_status", {"job_id": 3120}), ("get_weather", {"location": {"$re": "dayton"}, "units": "imperial"})]),
]

HAND = len(CASES)
for _category, _rows in (("flat", FLAT), ("select", SELECT), ("nested", NESTED), ("types", TYPES),
                         ("no_call", NO_CALL), ("multi_turn", MULTI_TURN), ("parallel", PARALLEL)):
    CASES += [(f"t{len(CASES) + i:03d}", _category, *row) for i, row in enumerate(_rows, 1)]


def records():
    return [{"id": cid, "category": cat, "tools": [TOOLS[t] for t in tools], "messages": messages,
             "expected_calls": [{"name": n, "arguments": a} for n, a in expected]}
            for cid, cat, tools, messages, expected in CASES]


if __name__ == "__main__":
    out = records()
    path = Path(__file__).resolve().parent / "tool_calls.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    counts = {}
    for c in out:
        counts[c["category"]] = counts.get(c["category"], 0) + 1
    print(f"{len(out)} cases {counts} -> {path}")
