# frozen_string_literal: true

require "sidekiq"
require_relative "../lib/python_runner"

module Transverse
  class ProcessInterviewWorker
    include Sidekiq::Job

    # Ruby orchestration layer: enqueue/session lifecycle in Ruby,
    # acoustic processing in the Python worker.
    def perform(input_path, num_speakers = nil, weights_json = nil, recording_context = nil)
      if File.extname(input_path) == ".json"
        PythonRunner.cluster_embeddings(input_path)
      else
        PythonRunner.diarize(input_path, num_speakers, weights_json, recording_context)
      end
    end
  end
end
