const authors = [
  { name: 'Baixuan Zhao', affiliations: '1' },
  { name: 'Xinyu Zhang', affiliations: '3' },
  { name: 'Huayu Zheng', affiliations: '1' },
  { name: 'Shuaicheng Liu', affiliations: '3' },
  { name: 'Xiongkuo Min', affiliations: '1' },
  { name: 'Guangtao Zhai', affiliations: '1' },
  { name: 'Xiaohong Liu', affiliations: '1,2', corresponding: true },
];

const tasks = [
  {
    number: '01',
    short: 'ID',
    title: 'Identity preservation',
    description: 'A face encoder measures identity drift and feeds the residual back into the latent identity condition.',
    metric: '+25.36%',
    metricLabel: 'relative facial similarity',
    reference: 'portrait-reference.png',
    comparison: 'portrait-comparison-2x3.gif',
    alt: 'Animated comparison between open-loop and closed-loop identity-preserving portrait generation.',
  },
  {
    number: '02',
    short: 'POSE',
    title: 'Pose control',
    description: 'A pose estimator senses spatial keypoint deviation and iteratively corrects the pose guidance map.',
    metric: '−27.71%',
    metricLabel: 'pose alignment error',
    reference: 'pose-reference.webp',
    comparison: 'pose-comparison.gif',
    alt: 'Animated comparison between open-loop and closed-loop pose-controlled image generation.',
  },
  {
    number: '03',
    short: 'DEPTH',
    title: 'Depth control',
    description: 'A monocular depth sensor closes the loop over dense geometry and sharpens foreground–background structure.',
    metric: '−28.50%',
    metricLabel: 'depth consistency error',
    reference: 'depth-reference.webp',
    comparison: 'depth-comparison.gif',
    alt: 'Animated comparison between open-loop and closed-loop depth-controlled image generation.',
  },
];

const basePath = process.env.NEXT_PUBLIC_BASE_PATH ?? '';
const asset = (name: string) => `${basePath}/assets/${name}`;

export default function Home() {
  return (
    <main>
      <nav className="site-nav" aria-label="Primary navigation">
        <div className="nav-links">
          <a href="#teaser">Teaser</a>
          <a href="#motivation">Motivation</a>
          <a href="#method">Method</a>
          <a href="#results">Results</a>
          <a href="#citation">Citation</a>
        </div>
      </nav>

      <section className="hero" id="top">
        <div className="eyebrow"><span>ECCV 2026</span></div>
        <h1>
          From Open Loop<br />
          <span>to Closed Loop</span>
        </h1>
        <p className="subtitle">
          A test-time iterative optimization framework for reference-consistent image generation.
        </p>
        <div className="authors" aria-label="Paper authors">
          {authors.map((author) => (
            <span key={author.name} className={author.corresponding ? 'corresponding' : ''}>
              {author.name}<sup>{author.affiliations}{author.corresponding ? '*' : ''}</sup>
            </span>
          ))}
        </div>
        <p className="affiliations">
          <span><sup>1</sup> Shanghai Jiao Tong University</span>
          <span><sup>2</sup> Shanghai Innovation Institute</span>
          <span><sup>3</sup> University of Electronic Science and Technology of China</span>
          <span className="corresponding-note"><sup>*</sup> Corresponding author</span>
        </p>
        <div className="hero-actions">
          <a className="button button-primary resource-link" href="https://arxiv.org/abs/2607.04691">
            <span className="arxiv-icon" aria-hidden="true">aX</span><span>arXiv</span>
          </a>
          <a className="button resource-link" href="https://github.com/zzdrill/From-Open-Loop-to-Closed-Loop">
            <svg className="github-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <path d="M15 22v-4a4.8 4.8 0 0 0-1-3.5c3.28 0 6.72-2 6.72-5.5A4.1 4.1 0 0 0 20 6.4 3.8 3.8 0 0 0 19.91 3S18.73 2.65 16 4.48a13.4 13.4 0 0 0-7 0C6.27 2.65 5.09 3 5.09 3A3.8 3.8 0 0 0 5 6.4 4.1 4.1 0 0 0 4.28 9c0 3.5 3.44 5.5 6.72 5.5A4.8 4.8 0 0 0 9 18v4" />
              <path d="M9 18c-4.51 2-5-2-7-2" />
            </svg>
            <span>Code</span>
          </a>
        </div>

        <div className="metrics" aria-label="Headline results">
          <div><strong>+25.36%</strong><span>facial similarity</span></div>
          <div><strong>−27.71%</strong><span>pose error</span></div>
          <div><strong>−28.50%</strong><span>depth error</span></div>
        </div>

        <div className="teaser-grid" id="teaser">
          {tasks.map((task) => (
            <figure className="teaser-card" key={task.short}>
              <div className="teaser-label"><span>{task.short}</span><b>{task.title}</b></div>
              <div className="teaser-visual">
                <img src={asset(task.comparison)} alt={task.alt} loading="lazy" />
              </div>
              <figcaption>
                <img src={asset(task.reference)} alt={`${task.title} reference condition`} loading="lazy" />
                <span>Reference condition</span>
              </figcaption>
            </figure>
          ))}
        </div>
      </section>

      <section className="abstract-section" id="abstract">
        <p className="section-index">00 / ABSTRACT</p>
        <div className="abstract-copy">
          <p className="lead">Reference conditions tell a generative model what we want. They do not tell us whether the model actually followed them.</p>
          <p>Existing controllable generation pipelines are predominantly open loop: the condition is injected once, then the model commits to an output without explicit verification. We reformulate reference-consistent generation as a dynamic tracking problem and wrap a modified PID controller around pre-trained diffusion pipelines.</p>
        </div>
        <div className="principles" aria-label="Framework properties">
          <article><span>01</span><h3>Training-free</h3><p>No fine-tuning, extra dataset, or weight modification.</p></article>
          <article><span>02</span><h3>Model-agnostic</h3><p>Treats the existing generator as a black-box control plant.</p></article>
          <article><span>03</span><h3>Plug-and-play</h3><p>Adds a lightweight feedback wrapper around current pipelines.</p></article>
        </div>
      </section>

      <section className="motivation-section" id="motivation">
        <div className="section-heading">
          <p>01 / MOTIVATION</p>
          <h2>Is controllable generation<br />a control problem?</h2>
          <span>Classical control systems sense their outputs, measure deviations from a desired target, and correct their inputs through feedback. Controllable image generation pursues the same goal: making an output track a reference.</span>
        </div>

        <div className="motivation-copy">
          <p>Most diffusion pipelines remain open loop. Once a condition is provided, the model generates an image without explicitly checking whether identity, pose, or geometry still matches the reference.</p>
          <p>We instead adopt a feedback-control perspective: sense the generation error at test time, feed it back, and iteratively refine the conditioning signal.</p>
        </div>

        <figure className="motivation-figure">
          <img src={asset('motivation-control-loop-gpt-image-2.png')} alt="Diagram comparing classical closed-loop motor control with closed-loop controllable image generation." width="1672" height="941" />
          <figcaption>
            <span>Classical control continuously measures the physical system.</span>
            <span>Our framework senses generated images and feeds residual errors back.</span>
          </figcaption>
        </figure>

        <div className="control-mapping" aria-label="Mapping from classical control systems to controllable image generation">
          <div><span>Reference / setpoint</span><b>Identity, pose, or depth condition</b></div>
          <div><span>Plant</span><b>Diffusion generation process</b></div>
          <div><span>Sensor</span><b>Visual encoder or estimator</b></div>
          <div><span>Feedback error</span><b>Reference-consistency residual</b></div>
          <div><span>Controller</span><b>Test-time condition optimization</b></div>
        </div>
      </section>

      <section className="figure-section" id="method">
        <div className="section-heading">
          <p>02 / THE IDEA</p>
          <h2>Generate. Sense. Correct.</h2>
          <span>A shared encoder measures the target and senses every generated result. The controller then updates the latent control signal from the observed error.</span>
        </div>
        <figure className="framework-card">
          <img src={asset('framework-overview.webp')} alt="Comparison of the open-loop baseline and the proposed closed-loop generation framework across identity, pose, and depth control." width="2400" height="1179" />
          <figcaption>
            <span>Open-loop generation commits once.</span>
            <span>Closed-loop generation measures the result and iteratively corrects it.</span>
          </figcaption>
        </figure>

        <div className="controller-row">
          <div className="loop-steps" aria-label="Closed-loop inference sequence">
            <div><b>1</b><span>Generate</span><small>Iₖ = 𝒢(uₖ, c)</small></div>
            <i aria-hidden="true">→</i>
            <div><b>2</b><span>Sense</span><small>ℱ(Iₖ)</small></div>
            <i aria-hidden="true">→</i>
            <div><b>3</b><span>Correct</span><small>uₖ₊₁ = 𝒞(u*, eₖ)</small></div>
            <i className="loop-back" aria-hidden="true">↵</i>
          </div>
          <div className="equation-card">
            <p>Modified PID controller</p>
            <code>uₖ₊₁ = u* + Kₚeₖ + Kᵢ∑eₙ + K<sub>d</sub>(eₖ − eₖ₋₁)</code>
            <span>The target state u* remains as a persistent base signal while PID terms perform residual correction.</span>
          </div>
        </div>
      </section>

      <section className="results-section" id="results">
        <div className="section-heading">
          <p>03 / RESULTS</p>
          <h2>Feedback beats<br />blind resampling.</h2>
          <span>Against best-of-N baselines with the same number of generation calls, directed correction converges more reliably than repeatedly drawing new samples.</span>
        </div>

        <div className="result-gallery">
          <figure><img src={asset('identity-gallery.webp')} alt="Qualitative identity-preserving comparisons across open-loop and closed-loop methods." loading="lazy" /><figcaption><b>Identity preservation</b><span>Maintains recognizable facial structure while changing pose, style, and context.</span></figcaption></figure>
          <figure><img src={asset('pose-gallery.webp')} alt="Qualitative pose-control comparisons across open-loop and closed-loop methods." loading="lazy" /><figcaption><b>Pose control</b><span>Corrects joint displacement and complex limb arrangements.</span></figcaption></figure>
          <figure><img src={asset('depth-gallery.webp')} alt="Qualitative depth-control comparisons across open-loop and closed-loop methods." loading="lazy" /><figcaption><b>Depth control</b><span>Recovers clearer foreground–background geometry.</span></figcaption></figure>
        </div>

        <div className="result-story result-story-wide">
          <div className="result-copy">
            <span>IDENTITY / RECURSIVE GENERATION</span>
            <h3>Slower identity drift over repeated edits.</h3>
            <p>Closing the loop continually pulls each new portrait back toward the reference identity, preserving recognizable facial structure across recursive generations.</p>
          </div>
          <img src={asset('recurrent.webp')} alt="Comparison of identity drift in recursive open-loop and closed-loop portrait generation." loading="lazy" />
        </div>
      </section>

      <section className="citation-section" id="citation">
        <div>
          <p>04 / CITE THIS WORK</p>
          <h2>Build the feedback loop.</h2>
          <span>If this framework supports your research, please cite our ECCV 2026 paper.</span>
        </div>
        <pre><code>{`@misc{zhao2026openloopclosedloop,
title         = {From Open Loop to Closed Loop: A Test-Time Iterative Optimization Framework for Reference-Consistent Image Generation},
author        = {Baixuan Zhao and Xinyu Zhang and Huayu Zheng and Shuaicheng Liu and Xiongkuo Min and Guangtao Zhai and Xiaohong Liu},
year          = {2026},
eprint        = {2607.04691},
archivePrefix = {arXiv},
primaryClass  = {cs.CV},
url           = {https://arxiv.org/abs/2607.04691}
}`}</code></pre>
      </section>

      <footer>
        <a className="wordmark footer-mark" href="#top"><span>CLOSED LOOP</span></a>
        <p>From one-shot prediction to continuous correction.</p>
        <span>ECCV 2026 · Shanghai Jiao Tong University</span>
      </footer>
    </main>
  );
}
