// Questionnaire page (tablet or laptop, outside the headset). Renders instruments defined on the
// server (NASA-TLX, Jian et al. trust, demographics, post-study) and posts responses to the session log.

import { api, params } from '../lib/api';
import type { Instrument, InstrumentItem } from '../lib/types';

export async function questionnaireMode(root: HTMLElement): Promise<void> {
  const sp = params();
  const sid = sp.get('session');
  const block = sp.get('block');
  const ids = (sp.get('instruments') ?? 'nasa_tlx,trust_jian').split(',').filter(Boolean);
  if (!sid) {
    root.innerHTML = '<div class="page narrow"><h1>Questionnaire</h1><p>Missing session. Open this page from the experimenter console.</p></div>';
    return;
  }
  const all = await api.get<Record<string, Instrument>>('/api/instruments');
  const instruments = ids.map((i) => all[i]).filter(Boolean);
  root.innerHTML = `<div class="page narrow questionnaire">
    <h1>${block !== null ? `Questions about block ${Number(block) + 1}` : 'Questionnaire'}</h1>
    <form id="f"></form></div>`;
  const form = root.querySelector<HTMLFormElement>('#f')!;
  for (const ins of instruments) form.appendChild(renderInstrument(ins));
  const submit = document.createElement('button');
  submit.type = 'submit';
  submit.textContent = 'Submit';
  submit.className = 'primary';
  form.appendChild(submit);
  const err = document.createElement('p');
  err.className = 'error';
  form.appendChild(err);
  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    const missing: string[] = [];
    const payloads = instruments.map((ins) => {
      const responses: Record<string, unknown> = {};
      for (const it of ins.items) {
        const v = readItem(form, ins.id, it);
        if (v === null || v === '') {
          if (it.type === 'scale') missing.push(it.label ?? it.text);
        } else responses[it.id] = v;
      }
      return { instrument: ins.id, block: block === null ? null : Number(block), responses };
    });
    if (missing.length) {
      err.textContent = `Please answer: ${missing.slice(0, 4).join('; ')}${missing.length > 4 ? ' ...' : ''}`;
      return;
    }
    submit.disabled = true;
    for (const p of payloads) await api.post(`/api/sessions/${encodeURIComponent(sid)}/questionnaire`, p);
    root.innerHTML = '<div class="page narrow"><h1>Thank you</h1><p>Your answers were saved. Please let the experimenter know.</p></div>';
  });
}

function renderInstrument(ins: Instrument): HTMLElement {
  const fs = document.createElement('fieldset');
  fs.innerHTML = `<legend>${ins.title}</legend>${ins.instructions ? `<p class="muted">${ins.instructions}</p>` : ''}`;
  for (const it of ins.items) fs.appendChild(renderItem(ins.id, it));
  return fs;
}

function renderItem(iid: string, it: InstrumentItem): HTMLElement {
  const wrap = document.createElement('div');
  wrap.className = `item ${it.type}`;
  const name = `${iid}.${it.id}`;
  const head = `<div class="q">${it.label ? `<strong>${it.label}.</strong> ` : ''}${it.text}</div>`;
  if (it.type === 'scale') {
    const min = it.min ?? 1;
    const max = it.max ?? 7;
    const step = it.step ?? 1;
    const opts: string[] = [];
    for (let v = min; v <= max; v += step) {
      opts.push(`<label class="tick" title="${v}"><input type="radio" name="${name}" value="${v}"><span>${step === 1 ? v : ''}</span></label>`);
    }
    wrap.innerHTML = `${head}<div class="scale ${step > 1 ? 'fine' : ''}">${opts.join('')}</div>
      <div class="anchors"><span>${it.anchors?.[0] ?? ''}</span><span>${it.anchors?.[1] ?? ''}</span></div>`;
  } else if (it.type === 'choice') {
    wrap.innerHTML = `${head}<div class="choices">${(it.options ?? []).map((o) => `<label><input type="radio" name="${name}" value="${o}"> ${o}</label>`).join('')}</div>`;
  } else if (it.type === 'number') {
    wrap.innerHTML = `${head}<input type="number" name="${name}" min="${it.min ?? ''}" max="${it.max ?? ''}">`;
  } else if (it.type === 'rank') {
    const items = (it.options ?? []).map((o) => `<li data-v="${o}"><span>${o}</span> <button type="button" data-up>up</button><button type="button" data-down>down</button></li>`);
    wrap.innerHTML = `${head}<ol class="rank" data-name="${name}">${items.join('')}</ol>`;
    wrap.querySelectorAll('button').forEach((b) =>
      b.addEventListener('click', () => {
        const li = b.closest('li')!;
        if (b.hasAttribute('data-up') && li.previousElementSibling) li.parentElement!.insertBefore(li, li.previousElementSibling);
        if (b.hasAttribute('data-down') && li.nextElementSibling) li.parentElement!.insertBefore(li.nextElementSibling, li);
      }),
    );
  } else {
    wrap.innerHTML = `${head}<textarea name="${name}" rows="3"></textarea>`;
  }
  return wrap;
}

function readItem(form: HTMLFormElement, iid: string, it: InstrumentItem): unknown {
  const name = `${iid}.${it.id}`;
  if (it.type === 'rank') {
    return [...form.querySelectorAll<HTMLLIElement>(`ol[data-name="${name}"] li`)].map((li) => li.dataset.v);
  }
  if (it.type === 'scale' || it.type === 'choice') {
    const el = form.querySelector<HTMLInputElement>(`input[name="${CSS.escape(name)}"]:checked`);
    if (!el) return null;
    return it.type === 'scale' ? Number(el.value) : el.value;
  }
  const el = form.querySelector<HTMLInputElement | HTMLTextAreaElement>(`[name="${CSS.escape(name)}"]`);
  if (!el || el.value === '') return null;
  return it.type === 'number' ? Number(el.value) : el.value;
}
