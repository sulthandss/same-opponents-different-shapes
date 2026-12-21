// whoscored_extract.js
// Aggregates Real Madrid's Opta events from one WhoScored match centre page into the
// format of data/raw/m_*.txt (one line per player).
//
// How to use:
//   1. Open a match page in your browser, e.g.
//      https://www.whoscored.com/matches/1993934/live/spain-laliga-2026-2027-barcelona-real-madrid
//   2. Open the developer console (F12 -> Console), paste this whole file, and press Enter.
//   3. Copy the printed text into a new data/raw/m_<key>.txt file and add the META line by hand.
//
// Cell format per player:  <window><phase>:<events>,<mean x>,<mean y>
//   window = 0..5 (15-minute windows, last one includes stoppage time)
//   phase  = P (on-ball touches) or D (defensive actions)
// Coordinates are Opta's 0-100 frame: the acting team attacks towards x = 100, y = 0 is its right touchline.

(() => {
  const TEAM_ID = 52; // Real Madrid on WhoScored
  const DEFENSIVE = new Set([7, 8, 12, 49, 74, 4, 44, 45, 10, 41, 67]); // tackle, interception, clearance, recovery, ...

  const html = document.documentElement.innerHTML;
  const start = html.indexOf("matchCentreData: ") + "matchCentreData: ".length;
  let text = html.slice(start, html.indexOf("matchCentreEventTypeJson", start));
  text = text.slice(0, text.lastIndexOf("}") + 1);
  const d = JSON.parse(text);

  const side = d.home.teamId === TEAM_ID ? "home" : "away";
  const team = d[side];
  const opp = d[side === "home" ? "away" : "home"];

  const agg = {};
  for (const e of d.events) {
    if (e.teamId !== TEAM_ID || !e.playerId || e.x == null) continue;
    if (!(e.isTouch || DEFENSIVE.has(e.type.value))) continue;
    if (e.period.value > 2) continue; // no extra time
    const w = Math.min(5, Math.floor(e.expandedMinute / 15));
    const phase = DEFENSIVE.has(e.type.value) ? "D" : "P";
    const cell = ((agg[e.playerId] ||= {})[w + phase] ||= [0, 0, 0]);
    cell[0] += 1; cell[1] += e.x; cell[2] += e.y;
  }

  const forms = (t) => t.formations.map((f) => `${f.formationName}@${f.startMinuteExpanded}-${f.endMinuteExpanded}`).join(" ");
  const lines = [
    `# ${d.startDate.slice(0, 10)} ${d.home.name} ${d.score} ${d.away.name} (Real Madrid ${side})`,
    `FORMS|${forms(team)}`,
    `OPFORMS|${forms(opp)}`,
  ];
  for (const p of team.players) {
    const a = agg[p.playerId];
    if (!a) continue;
    const cells = Object.entries(a)
      .map(([k, v]) => `${k}:${v[0]},${(v[1] / v[0]).toFixed(1)},${(v[2] / v[0]).toFixed(1)}`)
      .join("/");
    lines.push([p.playerId, p.name, p.position, p.isFirstEleven ? 1 : 0,
                p.subbedInExpandedMinute ?? "", p.subbedOutExpandedMinute ?? "", cells].join("|"));
  }
  const out = lines.join("\n");
  console.log(out);
  return out;
})();
