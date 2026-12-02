const goalInput = document.getElementById('goal');
const simulateCheckbox = document.getElementById('simulate');
const startButton = document.getElementById('start');
const clearButton = document.getElementById('clear');
const errorBanner = document.getElementById('error');
const workspace = document.getElementById('workspace');
const statusBadge = document.getElementById('status');
const currentStepBadge = document.getElementById('current-step');
const planList = document.getElementById('plan');
const traceContainer = document.getElementById('trace');
const reportWrap = document.getElementById('report-wrap');

let currentPlan = [];

function appendTraceItem(title, details, isError = false) {
  const item = document.createElement('div');
  item.className = isError ? 'trace-item is-error' : 'trace-item';

  const heading = document.createElement('strong');
  heading.textContent = title;
  item.appendChild(heading);

  if (details !== undefined && details !== null && details !== '') {
    const pre = document.createElement('pre');
    pre.textContent =
      typeof details === 'string' ? details : JSON.stringify(details, null, 2);
    item.appendChild(pre);
  }

  traceContainer.prepend(item);
}

function renderPlan(steps, activeStepNumber = null) {
  currentPlan = steps || [];
  planList.replaceChildren();

  if (currentPlan.length === 0) {
    const empty = document.createElement('li');
    empty.className = 'muted';
    empty.textContent = 'Plan will appear here';
    planList.appendChild(empty);
    return;
  }

  currentPlan.forEach((step, index) => {
    const stepNum = step.step || index + 1;
    const item = document.createElement('li');
    if (activeStepNumber === stepNum) {
      item.className = 'active-step';
    }
    item.textContent = step.objective;

    const meta = document.createElement('small');
    meta.textContent = `Suggested tool: ${step.tool_recommendation} · ${step.reason}`;
    item.appendChild(meta);
    planList.appendChild(item);
  });
}

function renderReport(report) {
  reportWrap.classList.remove('hidden');
  document.getElementById('topic').textContent = report.topic || 'Research Report';
  document.getElementById('summary').textContent = report.executive_summary || '';

  const findingsContainer = document.getElementById('findings');
  findingsContainer.replaceChildren();

  (report.key_findings || []).forEach((finding) => {
    const section = document.createElement('section');
    section.className = 'finding';

    const title = document.createElement('h3');
    title.textContent = finding.title;

    const summary = document.createElement('p');
    summary.textContent = finding.summary;

    const why = document.createElement('p');
    why.className = 'why';
    why.textContent = `Why it matters: ${finding.why_it_matters}`;

    section.append(title, summary, why);

    (finding.sources || []).forEach((source) => {
      const link = document.createElement('a');
      link.href = source.url;
      link.target = '_blank';
      link.rel = 'noopener noreferrer';
      link.textContent = `${source.title} ↗`;
      section.appendChild(link);
    });

    findingsContainer.appendChild(section);
  });

  const allSourcesList = document.getElementById('all-sources');
  allSourcesList.replaceChildren();
  (report.supporting_sources || []).forEach((source) => {
    const li = document.createElement('li');
    const link = document.createElement('a');
    link.href = source.url;
    link.target = '_blank';
    link.rel = 'noopener noreferrer';
    link.textContent = `${source.title} ↗`;
    li.appendChild(link);
    allSourcesList.appendChild(li);
  });

  const limitsList = document.getElementById('limits');
  limitsList.replaceChildren(
    ...(report.limitations || []).map((limitation) => {
      const li = document.createElement('li');
      li.textContent = limitation;
      return li;
    })
  );

  const stats = report.execution_summary || {};
  const recoveryText = stats.recovery_successful
    ? 'successful'
    : 'not needed / unsuccessful';
  document.getElementById('stats').textContent =
    `${stats.tool_calls || 0} tool calls · ${stats.retries || 0} retries · recovery ${recoveryText}`;
}

function handleStreamEvent(eventName, data) {
  if (eventName === 'plan_generated') {
    renderPlan(data.plan || [], 1);
    appendTraceItem('Research plan generated', data.plan);
  } else if (eventName === 'step_started') {
    currentStepBadge.textContent = `Step: ${data.step}`;
    renderPlan(currentPlan, data.step);
    appendTraceItem(`Step ${data.step} started`, data.objective);
  } else if (eventName === 'tool_selected') {
    appendTraceItem(`Selected tool: ${data.tool} (step ${data.step})`, {
      arguments: data.arguments,
      reason: data.explanation,
    });
  } else if (eventName === 'tool_completed') {
    appendTraceItem(`Tool completed: ${data.tool}`, data.result);
  } else if (eventName === 'tool_failed') {
    appendTraceItem(`Tool failed: ${data.tool}`, data.error, true);
  } else if (
    eventName === 'recovery_started' ||
    eventName === 'recovery_completed' ||
    eventName === 'plan_revised' ||
    eventName === 'evaluation'
  ) {
    if (eventName === 'plan_revised' && data.step) {
      const targetIndex = data.step - 1;
      if (targetIndex < currentPlan.length) {
        currentPlan[targetIndex] = {
          ...currentPlan[targetIndex],
          objective: data.objective,
          reason: 'Revised after evaluation',
        };
      } else {
        currentPlan.push({
          step: data.step,
          objective: data.objective,
          tool_recommendation: 'search or fetch',
          reason: 'Revised after evaluation',
        });
      }
      renderPlan(currentPlan, data.step);
    }
    appendTraceItem(eventName.replaceAll('_', ' '), data);
  } else if (
    eventName === 'report_generated' ||
    eventName === 'final' ||
    eventName === 'research_completed'
  ) {
    renderReport(data.report || data);
    statusBadge.innerHTML = '<i></i> Complete';
    if (eventName === 'report_generated') {
      appendTraceItem('Final report generated', 'Research complete');
    }
  } else if (eventName === 'error') {
    errorBanner.textContent = data.message || 'Research failed.';
    statusBadge.textContent = 'Failed';
    appendTraceItem('Research error', data.message, true);
  }
}

clearButton.addEventListener('click', () => {
  if (startButton.disabled) {
    return;
  }
  goalInput.value = '';
  errorBanner.textContent = '';
  currentPlan = [];
  currentStepBadge.textContent = 'Step: —';
  workspace.classList.add('hidden');
});

startButton.addEventListener('click', async () => {
  const goal = goalInput.value.trim();
  if (goal.length < 10) {
    errorBanner.textContent = 'Please enter a research goal with at least 10 characters.';
    return;
  }

  errorBanner.textContent = '';
  workspace.classList.remove('hidden');
  reportWrap.classList.add('hidden');
  currentPlan = [];
  currentStepBadge.textContent = 'Step: —';
  planList.innerHTML = '<li class="muted">Waiting for the planner…</li>';
  traceContainer.replaceChildren();
  statusBadge.innerHTML = '<span class="spinner"></span> Researching';

  startButton.disabled = true;
  startButton.textContent = 'Researching…';

  try {
    const response = await fetch('/api/research/stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        goal,
        simulate_failure: simulateCheckbox.checked,
      }),
    });

    if (!response.ok) {
      const errorPayload = await response.json().catch(() => ({}));
      throw new Error(errorPayload.detail || 'Request failed');
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const { value, done } = await reader.read();
      if (done) {
        break;
      }

      buffer += decoder.decode(value, { stream: true });
      let separatorIndex;
      while ((separatorIndex = buffer.indexOf('\n\n')) >= 0) {
        const block = buffer.slice(0, separatorIndex);
        buffer = buffer.slice(separatorIndex + 2);

        const eventMatch = block.match(/^event: (.+)$/m);
        const dataMatch = block.match(/^data: (.*)$/m);
        if (!eventMatch) {
          continue;
        }

        let parsedData = {};
        try {
          parsedData = JSON.parse(dataMatch ? dataMatch[1] : '{}');
        } catch {
          parsedData = {};
        }

        handleStreamEvent(eventMatch[1], parsedData);
      }
    }
  } catch (err) {
    errorBanner.textContent = err.message || 'Unable to complete research request.';
    statusBadge.textContent = 'Failed';
  } finally {
    startButton.disabled = false;
    startButton.textContent = 'Start Research →';
  }
});
