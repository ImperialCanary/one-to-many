import './styles.css';
import { api, params } from './lib/api';

type Mode = 'home' | 'author' | 'run' | 'console' | 'questionnaire';

async function home(root: HTMLElement): Promise<void> {
  const [instances, guidance, studies, sessions] = await Promise.all([
    api.get<{ id: string; role: string; n_parts: number }[]>('/api/instances').catch(() => []),
    api.get<{ id: string; title: string; reference: string }[]>('/api/guidance').catch(() => []),
    api.get<{ id: string; title: string; plans: string[] }[]>('/api/studies').catch(() => []),
    api.get<{ session: string; n_events: number }[]>('/api/sessions').catch(() => []),
  ]);
  root.innerHTML = `
    <div class="page">
      <h1>Confidently Wrong <span class="muted">study apparatus</span></h1>
      <p class="lead">Cross-instance AR guidance: author on a semantic splat of one instance, show it on another, and study
      what people do when the anchor lands on the wrong part.</p>
      <div class="cards">
        <a class="card" href="?mode=console"><h2>Experimenter console</h2><p>Start a session from a plan, drive the runtime,
          code behaviour, launch questionnaires.</p></a>
        <a class="card" href="?mode=author"><h2>Authoring</h2><p>Place part-anchored steps on the reference splat, name and
          merge parts, set registration landmarks.</p></a>
        <a class="card" href="?mode=run"><h2>Participant runtime</h2><p>Quest 3 passthrough AR, or desktop simulation.</p></a>
      </div>
      <div class="cols">
        <section><h2>Instances</h2><ul>${instances.map((i) => `<li><a href="?mode=author&instance=${i.id}">${i.id}</a>
          <span class="muted">${i.role}, ${i.n_parts} parts</span></li>`).join('') || '<li class="muted">none</li>'}</ul></section>
        <section><h2>Guidance</h2><ul>${guidance.map((g) => `<li><a href="?mode=author&instance=${g.reference}&guidance=${g.id}">${g.id}</a>
          <span class="muted">${g.title}</span></li>`).join('') || '<li class="muted">none</li>'}</ul></section>
        <section><h2>Studies</h2><ul>${studies.map((s) => `<li>${s.id} <span class="muted">${s.title}; ${s.plans.length} plans</span></li>`).join('') || '<li class="muted">none</li>'}</ul>
          <h2>Sessions</h2><ul>${sessions.slice(0, 8).map((s) => `<li><a href="?mode=console&session=${encodeURIComponent(s.session)}">${s.session}</a>
          <span class="muted">${s.n_events} events</span></li>`).join('') || '<li class="muted">none</li>'}</ul></section>
      </div>
    </div>`;
}

async function main(): Promise<void> {
  const root = document.getElementById('app')!;
  const mode = (params().get('mode') ?? 'home') as Mode;
  document.body.dataset.mode = mode;
  try {
    if (mode === 'author') await (await import('./modes/author')).authorMode(root);
    else if (mode === 'run') await (await import('./modes/run')).runMode(root);
    else if (mode === 'console') await (await import('./modes/console')).consoleMode(root);
    else if (mode === 'questionnaire') await (await import('./modes/questionnaire')).questionnaireMode(root);
    else await home(root);
    document.body.dataset.ready = '1';
  } catch (e) {
    root.innerHTML = `<div class="page narrow"><h1>Something went wrong</h1><pre class="error">${String(e)}</pre></div>`;
    document.body.dataset.ready = 'error';
    console.error(e);
  }
}

void main();
