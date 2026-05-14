const API_URL = 'http://localhost:5000/predict';

const SAMPLES = {
    1: "Barack Obama was born in Hawaii and studied at Harvard University in America.",
    2: "Elon Musk founded SpaceX and Tesla in California while Jeff Bezos built Amazon.",
    3: "The United Nations headquartered in New York met with Google and Microsoft leaders."
};

// Load sample text
function loadSample(num) {
    document.getElementById('inputText').value = SAMPLES[num];
}

// Main analyze function
async function analyze() {
    const text = document.getElementById('inputText').value.trim();

    if (!text) {
        alert('Please enter some text!');
        return;
    }

    // Show loading
    document.getElementById('loading').style.display = 'block';
    document.getElementById('outputSection').style.display = 'none';
    document.getElementById('analyzeBtn').disabled = true;

    try {
        const response = await fetch(API_URL, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text })
        });

        const data = await response.json();
        displayResults(data.results);

    } catch (error) {
        alert('Error connecting to server. Make sure backend is running!');
        console.error(error);
    } finally {
        document.getElementById('loading').style.display = 'none';
        document.getElementById('analyzeBtn').disabled = false;
    }
}

// Display results
function displayResults(results) {
    const outputText = document.getElementById('outputText');
    const entityList = document.getElementById('entityList');
    const outputSection = document.getElementById('outputSection');

    // Build highlighted text
    let html = '';
    let entities = {};

    let i = 0;
    while (i < results.length) {
        const { word, tag } = results[i];

        if (tag === 'O' || tag === 'PAD') {
            html += `<span class="word-o">${word}</span> `;
            i++;
        } else {
            // Get entity type (PER, LOC, ORG)
            const type = tag.split('-')[1];
            const cssClass = type === 'PER' ? 'word-per' : type === 'LOC' ? 'word-loc' : 'word-org';

            // Combine multi-word entities (B + I tags)
            let entityWords = [word];
            i++;
            while (i < results.length && results[i].tag === `I-${type}`) {
                entityWords.push(results[i].word);
                i++;
            }

            const fullEntity = entityWords.join(' ');
            html += `<span class="${cssClass}" title="${type}">${fullEntity}</span> `;

            // Add to entity list
            if (!entities[type]) entities[type] = new Set();
            entities[type].add(fullEntity);
        }
    }

    outputText.innerHTML = html;

    // Build entity cards
    let entityHTML = '';
    const icons = { PER: '👤', LOC: '📍', ORG: '🏢' };
    const labels = { PER: 'Person', LOC: 'Location', ORG: 'Organization' };

    for (const [type, words] of Object.entries(entities)) {
        for (const word of words) {
            entityHTML += `
                <div class="entity-card ${type}">
                    ${icons[type]} ${word}
                    <span class="badge ${type === 'PER' ? 'person' : type === 'LOC' ? 'location' : 'org'}">
                        ${labels[type]}
                    </span>
                </div>`;
        }
    }

    entityList.innerHTML = entityHTML || '<p style="color:#94a3b8">No entities found</p>';
    outputSection.style.display = 'block';
    outputSection.scrollIntoView({ behavior: 'smooth' });
}

// Allow Enter key + Ctrl
document.addEventListener('keydown', (e) => {
    if (e.ctrlKey && e.key === 'Enter') analyze();
});