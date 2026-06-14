/* ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
   Provenance graph — pure transform
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

   Input:
     events       — list of stage-event dicts from a vault
                    JSONL (same shape brain.Bridge.read_vault_run
                    returns; same shape the live Mind view
                    receives via bridge.orchestration_event).
     skillsIndex  — { name -> {filename, generated_at_ms,
                    description, rationale, needs_keys}, ... }
                    from Bridge.list_skills(). Used to mark
                    "skill_used" on PERFORM steps whose tool name
                    matches a built skill, and to populate the
                    detail panel of built-skill nodes.

   Output:
     { nodes: [...], edges: [...], legend: [...] }

   Stateless. Idempotent. Single source of truth = the events.
   Works on legacy records (no source_refs, no skill substeps)
   by just not adding those branches.

   Node shape (vis-network compatible + our own extras):
     {
       id: 'step-7' | 'skill-xyz' | 'src-https-example' | ...,
       label: 'Perform',          // short display label
       group: 'step' | 'skill_built' | 'skill_used'
              | 'source' | 'task' | 'substep' | 'failed',
       extra: {...full original event or skill meta...},
       hidden: false              // true for build sub-chain until
                                  // the skill node is clicked
     }
   Edge shape:
     {
       from: nodeId, to: nodeId,
       type: 'chained' | 'builds' | 'uses' | 'derived_from'
             | 'retry' | 'substep',
     }
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ */
(function () {
  "use strict";

  // ── Reasoning hygiene: a label has to fit in a node circle.
  function _short(text, n) {
    if (!text) return "";
    const s = String(text).replace(/\s+/g, " ").trim();
    return s.length > n ? s.slice(0, n - 1) + "…" : s;
  }
  function _slugify(s) {
    return String(s || "")
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-+|-+$/g, "")
      .slice(0, 40);
  }

  // Stages we DON'T render as their own step node. They're either
  // the goal (rendered as the task root) or sub-events that hang
  // off other nodes.
  const _SKIP_AS_STEP = new Set([
    "GET_TASK",        // → task root node, separate
    "SKILL_DESIGN",    // → build sub-chain under built-skill node
    "SKILL_VALIDATE",  //
    "SKILL_INSTALL",   //
    "SKILL_SMOKE",     //
  ]);

  // Stages that ARE steps in the chain. Order encodes which stages
  // we draw as the spine of the graph.
  const _STEP_STAGES = new Set([
    "DISSECT", "SKILL_CHECK", "SOLVE_AND_EXTEND",
    "PERFORM", "VERIFY_1", "VERIFY_2", "RETRY",
    "SAVE_SKILL", "SUMMARY_REPORT",
  ]);

  // Human-readable label per stage. Used for graph node labels.
  // Short; the panel shows the detail.
  const _STAGE_LABEL = {
    DISSECT:          "Dissect",
    SKILL_CHECK:      "Skill?",
    SOLVE_AND_EXTEND: "Extend",
    PERFORM:          "Perform",
    VERIFY_1:         "Verify ①",
    VERIFY_2:         "Verify ②",
    RETRY:            "Retry",
    SAVE_SKILL:       "Save skill",
    SUMMARY_REPORT:   "Done",
    SKILL_DESIGN:     "Design",
    SKILL_VALIDATE:   "Validate",
    SKILL_INSTALL:    "Install",
    SKILL_SMOKE:      "Smoke-test",
  };

  function buildGraph(events, skillsIndex) {
    skillsIndex = skillsIndex || {};
    const nodes = [];
    const edges = [];
    const seenSkillNodes  = new Set();   // name -> dedup skill nodes
    const seenSourceNodes = new Set();   // url -> dedup source nodes
    let prevStepId = null;

    if (!events || !events.length) {
      return { nodes: [], edges: [], legend: _legend() };
    }

    // ── 1. Task root (GET_TASK).
    const first = events[0] || {};
    const goal = (first.extra && first.extra.goal)
                 || first.reasoning
                 || "(task)";
    const taskId = "task";
    nodes.push({
      id: taskId,
      label: _short(goal, 80),
      group: "task",
      extra: { goal, t_ms: first.t_ms || 0 },
    });

    // Skill build sub-chains buffer: skill_name -> [events]
    // Flushed AFTER the SAVE_SKILL node is created so we can
    // attach the chain to that skill node.
    const skillSubchains = {};

    // ── 2. Walk events, building step nodes + their adjacent
    //      skill/source nodes.
    let stepIdx = 0;
    for (const ev of events) {
      const stage = ev.stage;

      // Skill substeps — buffer them keyed by skill_name. Attached
      // when we hit SAVE_SKILL (or never, if the run died before).
      if (stage === "SKILL_DESIGN" || stage === "SKILL_VALIDATE"
          || stage === "SKILL_INSTALL" || stage === "SKILL_SMOKE") {
        const sk = (ev.extra && ev.extra.skill_name) || "_unknown";
        (skillSubchains[sk] = skillSubchains[sk] || []).push(ev);
        continue;
      }

      if (_SKIP_AS_STEP.has(stage)) continue;
      if (!_STEP_STAGES.has(stage)) continue;

      stepIdx += 1;
      const stepId = "step-" + stepIdx;
      const status = ev.status || "thinking";
      const isFailed = (status === "failure");

      // The step node. Folds `tool_used` into the label so we
      // don't pollute the canvas with a node per tool.
      const stageLabel = _STAGE_LABEL[stage] || stage;
      const labelParts = [stageLabel];
      if (ev.tool) labelParts.push(ev.tool);
      const nodeLabel = labelParts.join("\n");

      nodes.push({
        id: stepId,
        label: nodeLabel,
        group: isFailed ? "failed" : "step",
        extra: ev,
      });

      // Spine edge from previous step (or task root for first).
      const from = prevStepId || taskId;
      edges.push({
        from: from,
        to:   stepId,
        type: "chained",
      });
      prevStepId = stepId;

      // ── RETRY: red loop-back edge to the previous PERFORM/step
      // that failed. RETRY.extra.failed_tool tells us which tool
      // failed; we draw the loop-back from the most recent step
      // whose tool matches that name. Falls back to "previous step"
      // if the lookup fails.
      if (stage === "RETRY") {
        const failedTool = (ev.extra && ev.extra.failed_tool) || null;
        let target = null;
        if (failedTool) {
          for (let i = nodes.length - 2; i >= 0; i--) {
            const n = nodes[i];
            if (n.group !== "step" && n.group !== "failed") continue;
            if (n.extra && n.extra.tool === failedTool) {
              target = n.id;
              break;
            }
          }
        }
        if (target && target !== stepId) {
          edges.push({
            from: stepId,
            to:   target,
            type: "retry",
          });
        }
      }

      // ── source_refs[] on the step → "source" nodes + derived-from
      // edges. The orchestrator attaches these on PERFORM-success
      // VERIFY_1 emits (per-tool extractor). Legacy records won't
      // have this field — skip silently.
      const refs = (ev.extra && Array.isArray(ev.extra.source_refs))
                   ? ev.extra.source_refs : [];
      for (const ref of refs) {
        if (!ref || !ref.value) continue;
        const srcKey = (ref.kind || "src") + "::" + ref.value;
        const srcId  = "src-" + _slugify(srcKey);
        if (!seenSourceNodes.has(srcKey)) {
          seenSourceNodes.add(srcKey);
          nodes.push({
            id: srcId,
            label: _short(ref.label || ref.value, 32),
            group: "source",
            extra: ref,
          });
        }
        edges.push({
          from: stepId,
          to:   srcId,
          type: "derived_from",
        });
      }

      // ── SAVE_SKILL: gold skill node + builds edge from this step
      // → the skill. Build sub-chain (if any) attached as hidden
      // children to be revealed on click.
      if (stage === "SAVE_SKILL") {
        const skillName = (ev.extra && (ev.extra.skill_built
                                        || ev.extra.skill_name))
                          || null;
        if (skillName) {
          const skId = "skill-built-" + _slugify(skillName);
          if (!seenSkillNodes.has(skId)) {
            seenSkillNodes.add(skId);
            const meta = skillsIndex[skillName] || {};
            nodes.push({
              id: skId,
              label: _short(skillName, 28),
              group: "skill_built",
              extra: {
                skill_name:  skillName,
                description: (ev.extra && ev.extra.description) || meta.description || "",
                rationale:   (ev.extra && ev.extra.rationale)   || meta.rationale   || "",
                filename:    meta.filename || null,
                generated_at_ms: meta.generated_at_ms || ev.t_ms || 0,
                run_id:      ev.run_id,
                origin_step: stepId,
              },
            });
            edges.push({
              from: stepId,
              to:   skId,
              type: "builds",
            });
            // Attach build sub-chain if we buffered any substeps
            // for THIS skill (joined on skill_name).
            const subs = skillSubchains[skillName] || [];
            let lastSubId = skId;
            subs.forEach((subEv, i) => {
              const subId = skId + "-sub-" + i;
              const subStatus = subEv.status || "thinking";
              const subFailed = (subStatus === "failure");
              nodes.push({
                id: subId,
                label: _STAGE_LABEL[subEv.stage] || subEv.stage,
                group: subFailed ? "failed_substep" : "substep",
                extra: subEv,
                hidden: true,            // revealed on skill click
              });
              edges.push({
                from: lastSubId,
                to:   subId,
                type: "substep",
                hidden: true,
              });
              lastSubId = subId;
            });
          }
        }
      }

      // ── PERFORM whose tool matches a built skill → "skill_used"
      // node. Distinguish from skill_built via the group field.
      // The lookup is against the persisted skills index; never
      // parses any prose. If skillsIndex hasn't loaded yet, this
      // branch silently no-ops.
      if (stage === "PERFORM" && ev.tool
          && Object.prototype.hasOwnProperty.call(skillsIndex, ev.tool)) {
        const skId = "skill-used-" + _slugify(ev.tool);
        if (!seenSkillNodes.has(skId)) {
          seenSkillNodes.add(skId);
          const meta = skillsIndex[ev.tool] || {};
          nodes.push({
            id: skId,
            label: _short(ev.tool, 28),
            group: "skill_used",
            extra: {
              skill_name:  ev.tool,
              description: meta.description || "",
              rationale:   meta.rationale   || "",
              filename:    meta.filename || null,
              generated_at_ms: meta.generated_at_ms || 0,
            },
          });
        }
        edges.push({
          from: stepId,
          to:   skId,
          type: "uses",
        });
      }
    }

    return { nodes, edges, legend: _legend() };
  }

  // ── Legend that hangs above the canvas.
  function _legend() {
    return [
      { group: "task",        label: "Goal",                    color: "#A5B4C4" },
      { group: "step",        label: "Step (tool inside)",      color: "#6DE1FF" },
      { group: "failed",      label: "Failed step",             color: "#F87171" },
      { group: "skill_built", label: "G built this skill",      color: "#F0B74A" },
      { group: "skill_used",  label: "G used a built skill",    color: "#C084FC" },
      { group: "source",      label: "External source",         color: "#8AD0FF" },
      { group: "substep",     label: "Build sub-step",          color: "#E2C9FF" },
    ];
  }

  // Expose
  window.VaultGraph = {
    buildGraph: buildGraph,
    legend:     _legend,
  };
})();
