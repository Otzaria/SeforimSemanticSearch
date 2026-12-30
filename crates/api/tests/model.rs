//! The query model the engine keeps beside its set: Otzaria's catalogue names it, the engine
//! downloads it, and a set opens with the model installed for it.

#[cfg(all(feature = "mock-embedding", not(feature = "onnx-backend")))]
#[path = "support/github.rs"]
mod github;

#[cfg(all(feature = "mock-embedding", not(feature = "onnx-backend")))]
#[path = "support/fixture.rs"]
mod fixture;

#[cfg(all(feature = "mock-embedding", not(feature = "onnx-backend")))]
mod with_fixture {
    use super::{fixture, github};
    use otzaria_semantic_search::semantic::model_package::validate_model;
    use seforim_semantic::update::check_for_updates;
    use seforim_semantic::*;
    use std::path::{Path, PathBuf};

    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("sem-model-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn request(vectors: &Path, fixture: &fixture::Fixture) -> UpdateRequest {
        UpdateRequest {
            client: Some(fixture.github.client()),
            ..UpdateRequest::new(
                vectors,
                fixture::LIBRARY_VERSION,
                github::CATALOG_URL,
                ReleaseSource {
                    api_base: github::API_BASE.into(),
                    web_base: Some(github::WEB_BASE.into()),
                    cached_releases: None,
                },
            )
        }
    }

    fn run(request: &UpdateRequest) -> Result<update::UpdateOutcome> {
        check_for_updates(request, &Default::default(), &CancellationToken::new())
    }

    fn checksum(graph: &Path) -> String {
        validate_model(graph).unwrap().checksum().to_string()
    }

    /// The model directories under `vectors/models`, staging and removal left out.
    fn models(vectors: &Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(model::models_dir(vectors))
            .map(|entries| {
                entries
                    .flatten()
                    .map(|e| e.file_name().to_string_lossy().into_owned())
                    .filter(|n| !n.starts_with('.'))
                    .collect()
            })
            .unwrap_or_default();
        names.sort();
        names
    }

    fn answers(engine: &Engine) -> (u64, u64) {
        let result = engine
            .search(
                &SearchRequest {
                    k: 3,
                    ..SearchRequest::new("ויאמר אלקים יהי אור")
                },
                &CancellationToken::new(),
            )
            .unwrap();
        assert!(result.semantic_available, "{:?}", result.fallback_reason);
        (result.hits[0].book_id, result.hits[0].line_index)
    }

    /// A fresh directory: one check installs the catalogue's model and the base, and the
    /// engine opens with the directory alone.
    #[test]
    fn a_fresh_directory_gets_its_model_and_opens_from_the_directory() {
        let scratch = Scratch::new("fresh");
        let fixture = fixture::write(&scratch.0.join("fixture"));
        let vectors = scratch.0.join("vectors");
        let outcome = run(&request(&vectors, &fixture)).unwrap();
        let model = outcome.model.unwrap();
        assert!(model.downloaded);
        assert_eq!(model.checksum, checksum(&fixture.model_path));
        assert_eq!(model.quantization, "int8");
        assert_eq!(models(&vectors), vec![model.checksum.clone()]);
        let engine = Engine::open(OpenRequest::new(&vectors)).unwrap();
        assert_eq!(answers(&engine), (1, 2));
        let info = engine.model_info();
        assert_eq!(info.family_id, fixture::FAMILY);
        assert_eq!(info.license[0].text, "A");
    }

    /// The served graph is not the one the catalogue pins: refused, nothing installed.
    #[test]
    fn a_model_that_is_not_the_catalogue_s_is_refused() {
        let scratch = Scratch::new("bad-model");
        let fixture = fixture::write(&scratch.0.join("fixture"));
        let vectors = scratch.0.join("vectors");
        fixture.github.put(
            &format!("{}/model.onnx", fixture::MODEL_BASE),
            b"not the graph".to_vec(),
        );
        let error = run(&request(&vectors, &fixture)).unwrap_err();
        assert!(
            matches!(&error, Error::Update(m) if m.contains("SHA-256")),
            "{error}"
        );
        assert!(models(&vectors).is_empty());
        assert!(Engine::vectors_info(&vectors).unwrap().is_none());
    }

    /// Otzaria's catalogue moves to a new model family: its model and its base are fetched
    /// while search answers from the old pair, the two switch together, and the old model is
    /// kept as the app keeps every profile's. A catalogue that goes back is not taken, and
    /// the update carries on with the last good one.
    #[test]
    fn the_catalogue_s_new_model_family_takes_over() {
        let scratch = Scratch::new("family");
        let fixture = fixture::write(&scratch.0.join("a"));
        let vectors = scratch.0.join("vectors");
        run(&request(&vectors, &fixture)).unwrap();
        let first = checksum(&fixture.model_path);
        let engine = Engine::open(OpenRequest::new(&vectors)).unwrap();
        assert_eq!(answers(&engine), (1, 2));

        // Model B: the stub again, its graph named otherwise, so another package.
        let out_b = scratch.0.join("b");
        let dir_b = out_b.join("model");
        let stub = fixture::model(&dir_b, "otzaria/Test-P64-v2", "B").0;
        let graph_b = dir_b.join("query.onnx");
        std::fs::rename(&stub, &graph_b).unwrap();
        let identity_b = fixture::model_identity_of("otzaria/Test-P64-v2", &graph_b);
        std::fs::write(
            dir_b.join("model.json"),
            serde_json::to_string_pretty(&identity_b).unwrap(),
        )
        .unwrap();
        let base_b = "https://github.com/Otzaria/SeforimSemanticSearch/releases/download/model-b";
        fixture::serve_model(&fixture.github, &graph_b, base_b);
        let b = fixture.for_model(&out_b, &graph_b, "vectors-test-b-");
        b.publish_base(fixture::LIBRARY_VERSION);
        let second = checksum(&graph_b);
        assert_ne!(first, second);
        let a = fixture::profile(
            "test-p64",
            "Test",
            &fixture.model_path,
            fixture::MODEL_BASE,
            fixture::PREFIX,
        );
        let profile_b = fixture::profile("test-b", "B", &graph_b, base_b, "vectors-test-b-");
        fixture::serve_catalogue(&fixture.github, 2, "test-b", &[a.clone(), profile_b]);

        let update = Engine::check_for_updates(request(&vectors, &fixture));
        while update.progress().state == UpdateState::Running {
            assert_eq!(answers(&engine), (1, 2));
        }
        let outcome = update.wait().unwrap();
        assert_eq!(outcome.to, Some(fixture::LIBRARY_VERSION));
        assert_eq!(outcome.packages[0].release_tag, b.release_tag(30));
        let model = outcome.model.unwrap();
        assert_eq!(
            (model.checksum.as_str(), model.label.as_str()),
            (second.as_str(), "B")
        );
        let mut both = vec![first.clone(), second.clone()];
        both.sort();
        assert_eq!(models(&vectors), both);
        assert!(engine.reload().is_err());
        drop(engine);
        let engine = Engine::open(OpenRequest::new(&vectors)).unwrap();
        assert_eq!(engine.model_info().family_id, "otzaria/Test-P64-v2");
        assert_eq!(engine.model_info().license[0].text, "B");
        assert_eq!(answers(&engine), (1, 2));

        // A catalogue that goes back: the last good one stays, and B with it.
        fixture::serve_catalogue(&fixture.github, 1, "test-p64", &[a]);
        let outcome = run(&request(&vectors, &fixture)).unwrap();
        assert!(!outcome.updated);
        assert_eq!(outcome.model.unwrap().checksum, second);
    }

    /// A retry after a failed model download fetches only the files still missing.
    #[test]
    fn a_retry_downloads_only_the_model_files_still_missing() {
        let scratch = Scratch::new("retry");
        let fixture = fixture::write(&scratch.0.join("fixture"));
        let vectors = scratch.0.join("vectors");
        let license = format!("{}/LICENSE", fixture::MODEL_BASE);
        let bytes = std::fs::read(fixture.model_path.parent().unwrap().join("LICENSE")).unwrap();
        fixture.github.remove(&license);
        assert!(run(&request(&vectors, &fixture)).is_err());
        let graph = fixture.model_path.file_name().unwrap().to_str().unwrap();
        assert!(fixture.github.log().iter().any(|l| l.ends_with(graph)));
        let license_bytes = bytes.len() as u64;
        fixture.github.put(&license, bytes);
        let plan = run(&UpdateRequest {
            check_only: true,
            ..request(&vectors, &fixture)
        })
        .unwrap()
        .plan
        .unwrap();
        assert_eq!(plan.model_bytes, license_bytes);
        assert_eq!(plan.bytes, license_bytes + plan.releases[0].bytes);
        fixture.github.clear_log();
        let progress = Default::default();
        let outcome = check_for_updates(
            &request(&vectors, &fixture),
            &progress,
            &CancellationToken::new(),
        )
        .unwrap();
        let progress = progress.into_inner().unwrap();
        assert_eq!(
            (progress.bytes_total, progress.bytes_done),
            (plan.bytes, plan.bytes)
        );
        assert_eq!(outcome.downloaded_bytes, plan.bytes);
        let model = outcome.model.unwrap();
        assert!(model.downloaded);
        let log = fixture.github.log();
        assert!(!log.iter().any(|l| l.ends_with(graph)), "{log:?}");
        assert!(log.iter().any(|l| l.ends_with("/LICENSE")), "{log:?}");
    }

    /// An installed model that lost its graph or its tokenizer, or holds a cut one, is no
    /// model: opening says so until a check can download that file, and only that file.
    #[test]
    fn a_damaged_model_is_downloaded_again() {
        for (file, cut) in [
            ("model.onnx", false),
            ("tokenizer.json", false),
            ("model.onnx", true),
        ] {
            let case = format!("{file}-{cut}");
            let scratch = Scratch::new(&format!("damaged-{case}"));
            let fixture = fixture::write(&scratch.0.join("fixture"));
            let vectors = scratch.0.join("vectors");
            let request = request(&vectors, &fixture);
            run(&request).unwrap();
            let model = checksum(&fixture.model_path);
            let installed = model::models_dir(&vectors).join(&model).join(file);
            let bytes = std::fs::read(&installed).unwrap();
            if cut {
                std::fs::write(&installed, &bytes[..bytes.len() / 2]).unwrap();
            } else {
                std::fs::remove_file(&installed).unwrap();
            }
            let missing = || {
                let error = Engine::open(OpenRequest::new(&vectors)).err().unwrap();
                assert!(matches!(error, Error::ModelMissing(_)), "{case}: {error}");
            };
            missing();
            if !cut {
                let info = Engine::vectors_info(&vectors).unwrap().unwrap();
                assert!(info.models_installed.is_empty(), "{case}");
            }

            // Only planned: the one file, and nothing fetched.
            let size = bytes.len() as u64;
            fixture.github.clear_log();
            let planned = run(&UpdateRequest {
                check_only: true,
                ..request.clone()
            })
            .unwrap();
            let plan = planned.plan.unwrap();
            assert_eq!((plan.bytes, plan.model_bytes), (size, size), "{case}");
            assert!(plan.releases.is_empty() && !planned.updated, "{case}");
            let fetched = || {
                let mut log = fixture.github.log();
                log.retain(|l| l.contains("/model-test/"));
                log
            };
            assert!(fetched().is_empty(), "{case}: {:?}", fetched());

            // It cannot be had, or comes damaged: no model still.
            let url = format!("{}/{file}", fixture::MODEL_BASE);
            fixture.github.remove(&url);
            assert!(run(&request).is_err(), "{case}");
            missing();
            fixture.github.put(&url, bytes[..bytes.len() / 2].to_vec());
            assert!(run(&request).is_err(), "{case}");
            missing();

            fixture.github.put(&url, bytes);
            fixture.github.clear_log();
            let outcome = run(&request).unwrap();
            assert!(outcome.model.unwrap().downloaded, "{case}");
            assert!(!outcome.updated && outcome.packages.is_empty(), "{case}");
            assert_eq!(outcome.downloaded_bytes, size, "{case}");
            let path = url.strip_prefix("https://").unwrap();
            assert_eq!(fetched(), [format!("GET {path}")], "{case}");
            assert_eq!(models(&vectors), [model], "{case}");
            let engine = Engine::open(OpenRequest::new(&vectors)).unwrap();
            assert_eq!(answers(&engine), (1, 2), "{case}");
            assert_eq!(engine.model_info().license[0].text, "A", "{case}");

            fixture.github.clear_log();
            assert!(!run(&request).unwrap().model.unwrap().downloaded, "{case}");
            assert!(fetched().is_empty(), "{case}: {:?}", fetched());
        }
    }

    /// The catalogue moves the model from the archived repository to this one: the files
    /// already downloaded are kept, and an installed model is not asked for again.
    #[test]
    fn a_moved_model_address_downloads_nothing_again() {
        const ARCHIVED: &str =
            "https://github.com/Otzaria/otzaria-semantic-search/releases/download/model-test";
        let scratch = Scratch::new("moved");
        let fixture = fixture::write(&scratch.0.join("fixture"));
        let vectors = scratch.0.join("vectors");
        let serve = |revision, base| {
            let (graph, prefix) = (&fixture.model_path, fixture::PREFIX);
            let profile = fixture::profile("test-p64", "Test", graph, base, prefix);
            fixture::serve_catalogue(&fixture.github, revision, "test-p64", &[profile]);
        };
        let model_requests = || {
            let mut log = fixture.github.log();
            log.retain(|l| l.contains("/model-test/"));
            log
        };

        // The first download stops at the licence, the last of the model's files.
        fixture::serve_model(&fixture.github, &fixture.model_path, ARCHIVED);
        fixture.github.remove(&format!("{ARCHIVED}/LICENSE"));
        serve(1, ARCHIVED);
        assert!(run(&request(&vectors, &fixture)).is_err());
        assert!(models(&vectors).is_empty());

        serve(2, fixture::MODEL_BASE);
        fixture.github.clear_log();
        let outcome = run(&request(&vectors, &fixture)).unwrap();
        assert!(outcome.model.unwrap().downloaded);
        let licence = format!("GET {}/LICENSE", &fixture::MODEL_BASE["https://".len()..]);
        assert_eq!(model_requests(), [licence]);

        // Installed, then moved: the next library version updates, and the set opens.
        serve(3, ARCHIVED);
        fixture.publish_base(31);
        fixture.publish_delta(30, 31);
        fixture.github.clear_log();
        let next = UpdateRequest {
            library_version: 31,
            ..request(&vectors, &fixture)
        };
        let outcome = run(&next).unwrap();
        assert_eq!(outcome.to, Some(31));
        assert!(!outcome.model.unwrap().downloaded);
        assert!(model_requests().is_empty(), "{:?}", model_requests());
        assert_eq!(models(&vectors), [checksum(&fixture.model_path)]);
        let engine = Engine::open(OpenRequest::new(&vectors)).unwrap();
        assert_eq!(answers(&engine), (1, 2));
    }

    /// A cancel while the base downloads leaves nothing installed and nothing half written.
    #[test]
    fn a_cancel_leaves_the_set_as_it_was() {
        let scratch = Scratch::new("cancel");
        let fixture = fixture::write(&scratch.0.join("fixture"));
        let vectors = scratch.0.join("vectors");
        let cancel = CancellationToken::new();
        cancel.cancel();
        let error = check_for_updates(&request(&vectors, &fixture), &Default::default(), &cancel)
            .unwrap_err();
        assert!(matches!(error, Error::Cancelled), "{error}");
        assert!(Engine::vectors_info(&vectors).unwrap().is_none());
    }
}
