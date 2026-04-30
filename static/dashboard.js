(function () {
  const MODES = [
    { id: "free", label: "Free" },
    { id: "warrior", label: "Warrior II" },
    { id: "plank", label: "Plank" },
    { id: "cobra", label: "Cobra" },
    { id: "squat", label: "Squat reps" },
    { id: "pushup", label: "Push-up reps" },
  ];

  const grid = document.getElementById("mode-buttons");
  const connPill = document.getElementById("conn-pill");
  const fpsPill = document.getElementById("fps-pill");
  const barMatch = document.getElementById("bar-match");
  const txtMatch = document.getElementById("txt-match");
  const txtVis = document.getElementById("txt-vis");
  const txtReps = document.getElementById("txt-reps");
  const txtRepDetail = document.getElementById("txt-rep-detail");
  const txtStatus = document.getElementById("txt-status");
  const angleBody = document.querySelector("#angle-table tbody");
  const btnLow = document.getElementById("btn-lowlight");
  const btnEuro = document.getElementById("btn-euro");
  const btnRecord = document.getElementById("btn-record");
  const txtRecordMsg = document.getElementById("txt-record-msg");

  let ws;
  let activeMode = "free";

  function showRecordResult(ok, message) {
    txtRecordMsg.hidden = false;
    txtRecordMsg.textContent = message;
    txtRecordMsg.className = "status record-msg " + (ok ? "ok" : "err");
  }

  function recordReference() {
    fetch("/api/record_reference", { method: "POST" })
      .then((r) => r.json())
      .then((j) => {
        showRecordResult(!!j.ok, j.message || (j.ok ? "Saved." : "Failed."));
      })
      .catch(() => {
        showRecordResult(false, "Could not reach server.");
      });
  }

  function sendMode(mode) {
    activeMode = mode;
    fetch("/api/mode/" + encodeURIComponent(mode), { method: "POST" }).catch(() => {});
    document.querySelectorAll(".mode-grid button").forEach((b) => {
      b.classList.toggle("active", b.dataset.mode === mode);
    });
  }

  MODES.forEach((m) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "btn" + (m.id === activeMode ? " active" : "");
    b.textContent = m.label;
    b.dataset.mode = m.id;
    b.addEventListener("click", () => sendMode(m.id));
    grid.appendChild(b);
  });

  btnLow.addEventListener("click", () => {
    fetch("/api/toggle_low_light", { method: "POST" }).catch(() => {});
  });

  if (btnEuro) {
    btnEuro.addEventListener("click", () => {
      fetch("/api/toggle_euro", { method: "POST" }).catch(() => {});
    });
  }

  btnRecord.addEventListener("click", recordReference);

  document.addEventListener("keydown", (e) => {
    if (e.target && /^(INPUT|TEXTAREA|SELECT)$/i.test(e.target.tagName)) return;
    if (e.key === "r" || e.key === "R") {
      e.preventDefault();
      recordReference();
    }
  });

  function gradeClass(g) {
    if (g === "good") return "grade-good";
    if (g === "fair") return "grade-fair";
    if (g === "miss") return "grade-miss";
    return "grade-occluded";
  }

  function renderAngles(angles, grades) {
    angleBody.innerHTML = "";
    const keys = Object.keys(angles || {}).sort();
    keys.forEach((k) => {
      const tr = document.createElement("tr");
      const g = grades[k] || "—";
      const gc = g === "occluded" ? "grade-occluded" : gradeClass(g);
      tr.innerHTML =
        "<td>" +
        k +
        "</td><td>" +
        angles[k] +
        '</td><td class="' +
        gc +
        '">' +
        g +
        "</td>";
      angleBody.appendChild(tr);
    });
  }

  // Dynamic gradient position for the score bar: shifts from red (left)
  // through yellow to green (right) based on the current score percentage.
  function updateBarGradient(score) {
    // background-position: 0% = red end, 100% = green end
    // Map score 0–100 to position 0%–100%
    const pos = Math.min(100, Math.max(0, score));
    barMatch.style.backgroundPosition = pos + "% 0";
  }

  function connect() {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    ws = new WebSocket(proto + "//" + location.host + "/ws");

    ws.onopen = () => {
      connPill.textContent = "Live";
      connPill.className = "pill pill-ok";
      fetch("/api/mode/" + encodeURIComponent(activeMode), { method: "POST" }).catch(
        () => {},
      );
    };

    ws.onclose = () => {
      connPill.textContent = "Reconnecting…";
      connPill.className = "pill pill-warn";
      setTimeout(connect, 1200);
    };

    ws.onerror = () => {
      connPill.textContent = "Socket error";
      connPill.className = "pill pill-warn";
    };

    ws.onmessage = (ev) => {
      let data;
      try {
        data = JSON.parse(ev.data);
      } catch {
        return;
      }
      if (data.error) {
        txtStatus.textContent = data.error;
        return;
      }

      fpsPill.textContent = "FPS " + (data.fps ?? "—");
      const m = data.match_score ?? 0;
      barMatch.style.width = Math.min(100, m) + "%";
      updateBarGradient(m);
      txtMatch.textContent = m.toFixed(0) + "%";
      txtVis.textContent =
        "Vis-weighted: " + (data.confidence_weighted_score ?? 0).toFixed(0) + "%";

      txtReps.textContent = String(data.reps ?? 0);
      const ra = data.rep_angle != null ? data.rep_angle + "°" : "—";
      const rl = data.rep_label || "";
      txtRepDetail.textContent =
        (data.dynamic_mode ? data.rep_state + " · " : "") +
        (rl ? rl + ": " + ra : data.rep_state || "—");

      txtStatus.textContent =
        data.status_msg ||
        (data.dynamic_mode
          ? "Rep mode: " + data.dynamic_mode
          : data.active_pose
            ? "Target: " + data.active_pose
            : "Select a pose or rep mode.");

      if (data.low_light) btnLow.classList.add("active");
      else btnLow.classList.remove("active");

      if (btnEuro) {
        if (data.euro_on) btnEuro.classList.add("active");
        else btnEuro.classList.remove("active");
      }

      renderAngles(data.angles, data.joint_grades || {});
    };
  }

  connect();
})();
