# Ruby orchestration

The optional orchestration layer uses Ruby 3.2.2, Sidekiq 7.2.0 and redis gem 5.0.8. Set `PYTHON` to the Python 3.10 environment executable. `PythonRunner` runs the scripts as Python modules from the project root.

```ruby
Transverse::PythonRunner.diarize("/path/interview.wav", 2)
Transverse::PythonRunner.diarize("/path/meeting.wav", 3)
Transverse::PythonRunner.diarize("/path/unknown-participants.wav") # Automatic speaker count
Transverse::PythonRunner.diarize("/path/excerpt.wav", 2, "/path/weights.json", "excerpt")
Transverse::PythonRunner.cluster_embeddings("/path/embeddings.json")
```

The Sidekiq worker accepts either a JSON embedding input or an audio path with optional speaker count, role weights and recording context (`full` or `excerpt`). A host application is responsible for persisting results.
