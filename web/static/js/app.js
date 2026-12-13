const text = document.getElementById('text');
const counter = document.getElementById('counter');
text.addEventListener('input', () => { counter.textContent = `${text.value.length.toLocaleString()} / 5,000`; });
document.getElementById('clear').addEventListener('click', () => { window.location.assign('/'); });
document.getElementById('checkin').addEventListener('submit', () => { const button = document.getElementById('submit'); button.disabled = true; button.textContent = 'Analyzing…'; });
window.addEventListener('pageshow', () => { const button = document.getElementById('submit'); button.disabled = false; button.textContent = 'Explore my text ↗'; });
