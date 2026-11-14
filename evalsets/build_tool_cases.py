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

if __name__ == "__main__":
    out = [{"id": cid, "category": cat, "tools": [TOOLS[t] for t in tools], "messages": messages,
            "expected_calls": [{"name": n, "arguments": a} for n, a in expected]}
           for cid, cat, tools, messages, expected in CASES]
    path = Path(__file__).resolve().parent / "tool_calls.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"{len(out)} cases -> {path}")
