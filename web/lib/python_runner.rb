# frozen_string_literal: true

require "json"
require "open3"

module Transverse
  class PythonRunner
    ROOT = File.expand_path("../..", __dir__)

    def self.cluster_embeddings(input_json)
      run("scripts/cluster_embeddings.py", input_json)
    end

    def self.assign_roles(clustered_json)
      run("scripts/assign_roles.py", clustered_json)
    end

    def self.diarize(audio_path, num_speakers = nil, weights_json = nil, recording_context = nil)
      args = [audio_path]
      args.concat(["--num-speakers", num_speakers]) if num_speakers
      args.concat(["--weights-json", weights_json]) if weights_json
      args.concat(["--recording-context", recording_context]) if recording_context
      run("scripts/diarize.py", *args)
    end

    def self.run(script, *args)
      module_name = script.delete_suffix(".py").tr("/", ".")
      command = [ENV.fetch("PYTHON", "python3"), "-m", module_name, *args.map(&:to_s)]
      stdout, stderr, status = Open3.capture3(*command, chdir: ROOT)
      raise "Python worker failed: #{stderr}" unless status.success?

      JSON.parse(stdout)
    end
  end
end
