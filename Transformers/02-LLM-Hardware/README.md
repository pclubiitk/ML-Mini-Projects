# Hardware for Large Language Models

## Precursor: CPU and GPU Architectures
### Central Processing Unit

- [How Do CPUs work?](https://www.youtube.com/watch?v=16zrEPOsIcI): Explains the working of the internals of a CPU via the analogy of a library; highly intuitive and a good starting point. 
- [CPU Architecture Explained](https://www.youtube.com/watch?v=GtVDTp826DE): Provides a great technical explanation of components of CPU, how they communicate and operate together to make the system work.
- [History of CPU Architectures](https://www.youtube.com/watch?v=6tbNew87fZU): a short high level intro to various architectures from Von Neumann to modern CPU architectures, explaining their bottlenecks and subsequent improvements
- [CPU cores and threads](https://www.youtube.com/watch?v=E2r04dKacE4): Non-technical and high level explanation of Cores and Threads, how they are different and why both are required in the first place 
- [Threads and Concurrency](https://www.youtube.com/watch?v=M9HHWFp84f0): A Deep Dive into internal workings of threads inside a core. Explains how processes are represented and executed in a single core architecture, how they used to be implemented before the concept of threading, architectural changes in order to incorporate the idea of threading in computation, how threads are represented and how their memory is manged.

For those interested in understanding concurrency, implementation of threads and their practical use cases in development, head to the [PClub Concurrency Guide](https://pclub.in/roadmap/2025/10/31/concurrency-roadmap/)

### Graphics Processing Unit 

- [How to Graphics Cards Work?](https://www.youtube.com/watch?v=h9Z4oGN89MU): Great visual explanation of the internal components of a GPU and their workings based on the GA102 chip architecture.
- [Physical differences between CUDA, Zen and Tensor Cores](https://www.youtube.com/watch?v=uBtuMsAY7J8)
- [Cornell Roadmap on GPU architecture:](https://cvw.cac.cornell.edu/gpu-architecture) Flashcard-based guide to understanding GPU architecture.
- [GPU Memory Heirarchy](https://medium.com/@sachinkalsi/flashattention-understanding-gpu-architecture-part-1-0a8a9a0bb725): Not a rigorous blog, but puts a few memory related concepts into context so do give it a quick read.

[The GPU Glossary](https://modal.com/gpu-glossary) a well structured roadmap where each 'keyword' is allotted it's own page: so it is fairly easy to find explanations of a given concept. Also great for a deeper dive into workings of the GPU.

---

## Transformer and Attention

It's necessary to have an idea of the basic architecture of transformers and attention in order to connect it to how the computations are executed on the hardware:
- [3B1B videos on Deep Learning and LLMS](https://www.youtube.com/watch?v=LPZh9BOjkQs&list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi&index=5): Videos 1 to 6
- [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/)

## Bottlenecks with respect to Transformers

- [ML computation first principles](https://horace.io/brrr_intro.html ): Puts a lot of hardware jargon into the ML context and explains the various forms of bottlenecks one faces during inference of and training ML models.
