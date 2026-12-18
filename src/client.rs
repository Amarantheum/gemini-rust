use crate::{
    batch::{BatchBuilder, BatchHandle},
    cache::{CacheBuilder, CachedContentHandle},
    embedding::{
        BatchContentEmbeddingResponse, BatchEmbedContentsRequest, ContentEmbeddingResponse,
        EmbedBuilder, EmbedContentRequest,
    },
    files::{
        handle::FileHandle,
        model::{File, ListFilesResponse},
    },
    generation::{ContentBuilder, GenerateContentRequest, GenerationResponse},
};
use eventsource_stream::{EventStreamError, Eventsource};
use flate2::{write::GzEncoder, Compression};
use futures::{Stream, StreamExt, TryStreamExt};
use mime::Mime;
use std::io::Write;
use reqwest::{
    header::{HeaderMap, HeaderName, HeaderValue, InvalidHeaderValue},
    Client, ClientBuilder, RequestBuilder, Response,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use snafu::{OptionExt, ResultExt, Snafu};
use std::{
    fmt::{self, Formatter},
    pin::Pin,
    sync::{Arc, LazyLock},
};
use tracing::{instrument, Level, Span};
use url::Url;

use crate::batch::model::*;
use crate::cache::model::*;

/// Type alias for streaming generation responses
///
/// A pinned, boxed stream that yields `GenerationResponse` chunks as they arrive
/// from the API. Used for streaming content generation to receive partial results
/// before the complete response is ready.
pub type GenerationStream = Pin<Box<dyn Stream<Item = Result<GenerationResponse, Error>> + Send>>;

static DEFAULT_BASE_URL: LazyLock<Url> = LazyLock::new(|| {
    Url::parse("https://generativelanguage.googleapis.com/v1beta/")
        .expect("unreachable error: failed to parse default base URL")
});

#[derive(Debug, Default, Clone, PartialEq, Eq, Hash, Deserialize, Serialize)]
pub enum Model {
    #[default]
    #[serde(rename = "models/gemini-2.5-flash")]
    Gemini25Flash,
    #[serde(rename = "models/gemini-2.5-flash-lite")]
    Gemini25FlashLite,
    #[serde(rename = "models/gemini-2.5-flash-image")]
    Gemini25FlashImage,
    #[serde(rename = "models/gemini-2.5-pro")]
    Gemini25Pro,
    #[serde(rename = "models/gemini-3-flash-preview")]
    Gemini3Flash,
    #[serde(rename = "models/gemini-3-pro-preview")]
    Gemini3Pro,
    #[serde(rename = "models/gemini-3-pro-image-preview")]
    Gemini3ProImage,
    #[serde(rename = "models/text-embedding-004")]
    TextEmbedding004,
    #[serde(untagged)]
    Custom(String),
}

impl Model {
    pub fn as_str(&self) -> &str {
        match self {
            Model::Gemini25Flash => "models/gemini-2.5-flash",
            Model::Gemini25FlashLite => "models/gemini-2.5-flash-lite",
            Model::Gemini25FlashImage => "models/gemini-2.5-flash-image",
            Model::Gemini25Pro => "models/gemini-2.5-pro",
            Model::Gemini3Flash => "models/gemini-3-flash-preview",
            Model::Gemini3Pro => "models/gemini-3-pro-preview",
            Model::Gemini3ProImage => "models/gemini-3-pro-image-preview",
            Model::TextEmbedding004 => "models/text-embedding-004",
            Model::Custom(model) => model,
        }
    }
}

impl From<String> for Model {
    fn from(model: String) -> Self {
        Self::Custom(model)
    }
}

impl fmt::Display for Model {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Model::Gemini25Flash => write!(f, "models/gemini-2.5-flash"),
            Model::Gemini25FlashLite => write!(f, "models/gemini-2.5-flash-lite"),
            Model::Gemini25FlashImage => write!(f, "models/gemini-2.5-flash-image"),
            Model::Gemini25Pro => write!(f, "models/gemini-2.5-pro"),
            Model::Gemini3Flash => write!(f, "models/gemini-3-flash-preview"),
            Model::Gemini3Pro => write!(f, "models/gemini-3-pro-preview"),
            Model::Gemini3ProImage => write!(f, "models/gemini-3-pro-image-preview"),
            Model::TextEmbedding004 => write!(f, "models/text-embedding-004"),
            Model::Custom(model) => write!(f, "{model}"),
        }
    }
}

#[derive(Debug, Snafu)]
#[snafu(visibility(pub))]
pub enum Error {
    #[snafu(display("failed to parse API key"))]
    InvalidApiKey {
        source: InvalidHeaderValue,
    },

    #[snafu(display("failed to construct URL (probably incorrect model name): {suffix}"))]
    ConstructUrl {
        source: url::ParseError,
        suffix: String,
    },

    PerformRequestNew {
        source: reqwest::Error,
    },

    #[snafu(display("failed to perform request to '{url}'"))]
    PerformRequest {
        source: reqwest::Error,
        url: Url,
    },

    #[snafu(display(
        "bad response from server; code {code}; description: {}",
        description.as_deref().unwrap_or("none")
    ))]
    BadResponse {
        /// HTTP status code
        code: u16,
        /// HTTP error description
        description: Option<String>,
    },

    MissingResponseHeader {
        header: String,
    },

    #[snafu(display("failed to obtain stream SSE part"))]
    BadPart {
        source: EventStreamError<reqwest::Error>,
    },

    #[snafu(display("failed to deserialize JSON response"))]
    Deserialize {
        source: serde_json::Error,
    },

    #[snafu(display("failed to generate content"))]
    DecodeResponse {
        source: reqwest::Error,
    },

    #[snafu(display("failed to parse URL"))]
    UrlParse {
        source: url::ParseError,
    },

    #[snafu(display("I/O error during file operations"))]
    Io {
        source: std::io::Error,
    },

    #[snafu(display("operation timed out: {name}"))]
    OperationTimeout {
        name: String,
    },

    #[snafu(display("operation failed: {name}, code: {code}, message: {message}"))]
    OperationFailed {
        name: String,
        code: i32,
        message: String,
    },

    #[snafu(display("invalid resource name: {name}"))]
    InvalidResourceName {
        name: String,
    },

    #[snafu(display("failed to obtain an access token: {message}"))]
    Auth {
        message: String,
    },
}

/// Supplies OAuth2 access tokens for bearer-authenticated backends (Vertex AI).
///
/// Implementations are expected to cache and refresh tokens themselves; the
/// client asks for a token on every request.
#[async_trait::async_trait]
pub trait TokenProvider: Send + Sync + fmt::Debug {
    async fn token(&self) -> Result<String, String>;
}

/// Addressing for the Vertex AI backend: requests go to
/// `{root}/projects/{project}/locations/{location}/publishers/google/models/{model}`
/// and cached contents live under `projects/{project}/locations/{location}`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VertexLocation {
    pub project: String,
    pub location: String,
}

impl VertexLocation {
    /// `projects/{project}/locations/{location}`
    pub fn parent(&self) -> String {
        format!("projects/{}/locations/{}", self.project, self.location)
    }

    /// Default API root for this location, e.g. `https://aiplatform.googleapis.com/v1/`
    /// for `global` and `https://us-central1-aiplatform.googleapis.com/v1/` otherwise.
    pub fn default_root(&self, api_version: &str) -> Url {
        let host = if self.location == "global" {
            "aiplatform.googleapis.com".to_string()
        } else {
            format!("{}-aiplatform.googleapis.com", self.location)
        };
        Url::parse(&format!("https://{host}/{api_version}/"))
            .expect("project/location must be URL-safe")
    }

    /// Full Vertex resource name for a model given in any of the Gemini API
    /// (`models/x`, `x`) or Vertex (`publishers/google/models/x`,
    /// `projects/.../models/x`) spellings.
    pub fn model_resource(&self, model: &str) -> String {
        if model.starts_with("projects/") {
            return model.to_string();
        }
        if model.starts_with("publishers/") {
            return format!("{}/{model}", self.parent());
        }
        let bare = model.strip_prefix("models/").unwrap_or(model);
        format!("{}/publishers/google/models/{bare}", self.parent())
    }
}

/// Internal client for making requests to the Gemini API
#[derive(Debug)]
pub struct GeminiClient {
    http_client: Client,
    pub model: Model,
    base_url: Url,
    /// Bearer-token auth (Vertex). `None` means the API key header is used.
    token_provider: Option<Arc<dyn TokenProvider>>,
    /// Set when talking to Vertex AI rather than the Gemini Developer API.
    vertex: Option<VertexLocation>,
}

impl GeminiClient {
    /// Create a new client with custom base URL
    fn with_base_url<K: AsRef<str>, M: Into<Model>>(
        client_builder: ClientBuilder,
        api_key: K,
        model: M,
        base_url: Url,
    ) -> Result<Self, Error> {
        let headers = HeaderMap::from_iter([(
            HeaderName::from_static("x-goog-api-key"),
            HeaderValue::from_str(api_key.as_ref()).context(InvalidApiKeySnafu)?,
        )]);

        let http_client = client_builder
            .default_headers(headers)
            .build()
            .expect("all parameters must be valid");

        Ok(Self {
            http_client,
            model: model.into(),
            base_url,
            token_provider: None,
            vertex: None,
        })
    }

    /// Create a client for Vertex AI: bearer-token auth (no API key header),
    /// `base_url` is the API root (e.g. `https://aiplatform.googleapis.com/v1/`)
    /// and the model is rewritten to its full Vertex resource name.
    fn vertex<M: Into<Model>>(
        client_builder: ClientBuilder,
        model: M,
        base_url: Url,
        location: VertexLocation,
        token_provider: Arc<dyn TokenProvider>,
    ) -> Result<Self, Error> {
        let http_client = client_builder.build().expect("all parameters must be valid");
        let model: Model = model.into();
        let model = Model::Custom(location.model_resource(model.as_str()));
        Ok(Self {
            http_client,
            model,
            base_url,
            token_provider: Some(token_provider),
            vertex: Some(location),
        })
    }

    /// The Vertex location this client addresses, if it is a Vertex client.
    pub fn vertex_location(&self) -> Option<&VertexLocation> {
        self.vertex.as_ref()
    }

    /// Check the response status code and return an error if it is not successful
    #[tracing::instrument(skip_all, err)]
    async fn check_response(response: Response) -> Result<Response, Error> {
        let status = response.status();
        if !status.is_success() {
            let description = response.text().await.ok();
            BadResponseSnafu {
                code: status.as_u16(),
                description,
            }
            .fail()
        } else {
            Ok(response)
        }
    }

    /// Performs an HTTP request to the Gemini API with standardized error handling.
    ///
    /// This method provides a generic way to make HTTP requests to the Gemini API with
    /// consistent error handling, response checking, and deserialization. It handles:
    /// - Building the HTTP request using a provided builder function
    /// - Sending the request and handling network errors
    /// - Checking the response status code for errors
    /// - Deserializing the response using a provided deserializer function
    ///
    /// # Type Parameters
    /// * `B` - A function that takes a `&Client` and returns a `RequestBuilder`
    /// * `D` - An async function that takes ownership of a `Response` and returns a `Result<T, Error>`
    /// * `T` - The type of the deserialized response
    ///
    /// # Note
    /// The `AsyncFn` trait is a standard Rust feature (stabilized in v1.85) and does not
    /// require any additional imports or feature flags.
    ///
    /// # Parameters
    /// * `builder` - A function that constructs the HTTP request using the client
    /// * `deserializer` - An async function that processes the response into the desired type
    ///
    /// # Examples
    ///
    /// Basic HTTP operations:
    /// ```no_run
    /// # use gemini_rust::client::*;
    /// # use reqwest::Response;
    /// # use url::Url;
    /// # use serde_json::Value;
    /// # use snafu::ResultExt;
    /// # async fn examples(client: &GeminiClient) -> Result<(), Box<dyn std::error::Error>> {
    /// # let url: Url = "https://example.com".parse()?;
    /// # let request = Value::Null;
    ///
    /// // POST request with JSON payload
    /// let _response : () = client
    ///     .perform_request(
    ///         |c| c.post(url.clone()).json(&request),
    ///         async |r| r.json().await.context(DecodeResponseSnafu),
    ///     )
    ///     .await?;
    ///
    /// // GET request with JSON response
    /// let _response : () = client
    ///     .perform_request(
    ///         |c| c.get(url.clone()),
    ///         async |r| r.json().await.context(DecodeResponseSnafu),
    ///     )
    ///     .await?;
    ///
    /// // DELETE request with no response body
    /// let _response = client
    ///     .perform_request(|c| c.delete(url), async |_r| Ok(()))
    ///     .await?;
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// Request returning a stream:
    /// ```no_run
    /// # use gemini_rust::client::*;
    /// # use reqwest::Response;
    /// # use url::Url;
    /// # use serde_json::Value;
    /// # async fn example(client: &GeminiClient) -> Result<(), Box<dyn std::error::Error>> {
    /// # let url: Url = "https://example.com".parse()?;
    /// # let request = Value::Null;
    /// let _stream = client
    ///     .perform_request(
    ///         |c| c.post(url).json(&request),
    ///         async |r| Ok(r.bytes_stream()),
    ///     )
    ///     .await?;
    /// # Ok(())
    /// # }
    /// ```
    #[tracing::instrument(skip_all)]
    #[doc(hidden)]
    pub async fn perform_request<
        B: FnOnce(&Client) -> RequestBuilder,
        D: AsyncFn(Response) -> Result<T, Error>,
        T,
    >(
        &self,
        builder: B,
        deserializer: D,
    ) -> Result<T, Error> {
        let mut request = builder(&self.http_client);
        if let Some(provider) = &self.token_provider {
            let token = provider
                .token()
                .await
                .map_err(|message| Error::Auth { message })?;
            request = request.bearer_auth(token);
        }
        tracing::debug!("request built successfully");
        let response = request.send().await.context(PerformRequestNewSnafu)?;
        tracing::debug!("response received successfully");
        let response = Self::check_response(response).await?;
        tracing::debug!("response ok");
        deserializer(response).await
    }

    /// Perform a GET request and deserialize the JSON response.
    ///
    /// This is a convenience wrapper around [`perform_request`](Self::perform_request).
    #[tracing::instrument(skip(self), fields(request.type = "get", request.url = %url))]
    async fn get_json<T: serde::de::DeserializeOwned>(&self, url: Url) -> Result<T, Error> {
        self.perform_request(
            |c| c.get(url),
            async |r| r.json().await.context(DecodeResponseSnafu),
        )
        .await
    }

    /// Perform a POST request with JSON body and deserialize the JSON response.
    ///
    /// This is a convenience wrapper around [`perform_request`](Self::perform_request).
    /// Minimum size in bytes to apply gzip compression (1KB)
    const COMPRESSION_THRESHOLD: usize = 1024;

    #[tracing::instrument(skip(self, body), fields(request.type = "post", request.url = %url))]
    async fn post_json<Req: serde::Serialize, Res: serde::de::DeserializeOwned>(
        &self,
        url: Url,
        body: &Req,
    ) -> Result<Res, Error> {
        self.post_json_with_headers(url, body, &[]).await
    }

    async fn post_json_with_headers<Req: serde::Serialize, Res: serde::de::DeserializeOwned>(
        &self,
        url: Url,
        body: &Req,
        extra_headers: &[(&'static str, &'static str)],
    ) -> Result<Res, Error> {
        let with_headers = |mut r: RequestBuilder| {
            for (name, value) in extra_headers {
                r = r.header(*name, *value);
            }
            r
        };
        // Serialize to JSON
        let json_bytes = serde_json::to_vec(body).unwrap_or_default();
        let original_size = json_bytes.len();

        // Only compress if above threshold
        if original_size >= Self::COMPRESSION_THRESHOLD {
            let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
            encoder.write_all(&json_bytes).unwrap();
            let compressed_bytes = encoder.finish().unwrap();
            let compressed_size = compressed_bytes.len();

            tracing::debug!(
                original_bytes = original_size,
                compressed_bytes = compressed_size,
                compression_ratio = format!("{:.1}%", (1.0 - (compressed_size as f64 / original_size as f64)) * 100.0),
                "request body compressed with gzip"
            );

            self.perform_request(
                |c| with_headers(c.post(url))
                    .header("Content-Encoding", "gzip")
                    .header("Content-Type", "application/json")
                    .body(compressed_bytes),
                async |r| r.json().await.context(DecodeResponseSnafu),
            )
            .await
        } else {
            tracing::trace!(
                original_bytes = original_size,
                threshold = Self::COMPRESSION_THRESHOLD,
                "request body below compression threshold"
            );

            self.perform_request(
                |c| with_headers(c.post(url)).json(body),
                async |r| r.json().await.context(DecodeResponseSnafu),
            )
            .await
        }
    }

    /// Vertex selects Flex with request headers rather than the Gemini API's
    /// `serviceTier` body field: move a requested tier into headers (and out
    /// of the body, which Vertex does not define). Gemini API: unchanged.
    fn vertex_tier_headers(&self, request: &mut GenerateContentRequest) -> &'static [(&'static str, &'static str)] {
        if self.vertex.is_none() {
            return &[];
        }
        match request.service_tier.take().as_deref() {
            Some("flex") => &[
                ("X-Vertex-AI-LLM-Request-Type", "shared"),
                ("X-Vertex-AI-LLM-Shared-Request-Type", "flex"),
            ],
            Some("priority") => &[
                ("X-Vertex-AI-LLM-Request-Type", "shared"),
                ("X-Vertex-AI-LLM-Shared-Request-Type", "priority"),
            ],
            _ => &[],
        }
    }

    /// Generate content
    #[instrument(skip_all, fields(
        model,
        messages.parts.count = request.contents.len(),
        tools.present = request.tools.is_some(),
        system.instruction.present = request.system_instruction.is_some(),
        cached.content.present = request.cached_content.is_some(),
        usage.prompt_tokens,
        usage.candidates_tokens,
        usage.thoughts_tokens,
        usage.cached_content_tokens,
        usage.total_tokens,
    ), ret(level = Level::TRACE), err)]
    pub(crate) async fn generate_content_raw(
        &self,
        mut request: GenerateContentRequest,
    ) -> Result<GenerationResponse, Error> {
        let url = self.build_url("generateContent")?;
        let headers = self.vertex_tier_headers(&mut request);
        let mut response: GenerationResponse = self.post_json_with_headers(url, &request, headers).await?;
        if let Some(usage) = response.usage_metadata.as_mut() {
            usage.tier_from_traffic_type();
        }

        // Record usage metadata
        if let Some(usage) = &response.usage_metadata {
            #[rustfmt::skip]
            Span::current()
                .record("usage.prompt_tokens", usage.prompt_token_count)
                .record("usage.candidates_tokens", usage.candidates_token_count)
                .record("usage.thoughts_tokens", usage.thoughts_token_count)
                .record("usage.cached_content_tokens", usage.cached_content_token_count)
                .record("usage.total_tokens", usage.total_token_count);

            tracing::debug!("generation usage evaluated");
        }

        Ok(response)
    }

    /// Generate content with streaming
    #[instrument(skip_all, fields(
        model,
        messages.parts.count = request.contents.len(),
        tools.present = request.tools.is_some(),
        system.instruction.present = request.system_instruction.is_some(),
        cached.content.present = request.cached_content.is_some(),
    ), err)]
    pub(crate) async fn generate_content_stream(
        &self,
        mut request: GenerateContentRequest,
    ) -> Result<GenerationStream, Error> {
        let tier_headers = self.vertex_tier_headers(&mut request);
        let with_headers = |mut r: RequestBuilder| {
            for (name, value) in tier_headers {
                r = r.header(*name, *value);
            }
            r
        };
        let mut url = self.build_url("streamGenerateContent")?;
        url.query_pairs_mut().append_pair("alt", "sse");

        // Serialize request body
        let json_bytes = serde_json::to_vec(&request).unwrap_or_default();
        let original_size = json_bytes.len();

        // Only compress if above threshold
        let stream = if original_size >= Self::COMPRESSION_THRESHOLD {
            let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
            encoder.write_all(&json_bytes).unwrap();
            let compressed_bytes = encoder.finish().unwrap();
            let compressed_size = compressed_bytes.len();

            tracing::debug!(
                original_bytes = original_size,
                compressed_bytes = compressed_size,
                compression_ratio = format!("{:.1}%", (1.0 - (compressed_size as f64 / original_size as f64)) * 100.0),
                "stream request body compressed with gzip"
            );

            self.perform_request(
                |c| with_headers(c.post(url))
                    .header("Content-Encoding", "gzip")
                    .header("Content-Type", "application/json")
                    .body(compressed_bytes),
                async |r| Ok(r.bytes_stream()),
            )
            .await?
        } else {
            tracing::trace!(
                original_bytes = original_size,
                threshold = Self::COMPRESSION_THRESHOLD,
                "stream request body below compression threshold"
            );

            self.perform_request(
                |c| with_headers(c.post(url)).json(&request),
                async |r| Ok(r.bytes_stream()),
            )
            .await?
        };

        Ok(Box::pin(
            stream
                .eventsource()
                .map(|event| event.context(BadPartSnafu))
                .and_then(|event| async move {
                    let mut response = serde_json::from_str::<GenerationResponse>(&event.data)
                        .context(DeserializeSnafu)?;
                    if let Some(usage) = response.usage_metadata.as_mut() {
                        usage.tier_from_traffic_type();
                    }
                    Ok(response)
                }),
        ))
    }

    /// Count tokens for content
    #[instrument(skip_all, fields(
        model,
        messages.parts.count = request.contents.len(),
    ))]
    pub(crate) async fn count_tokens(
        &self,
        request: GenerateContentRequest,
    ) -> Result<crate::generation::CountTokensResponse, Error> {
        let url = self.build_url("countTokens")?;
        // Wrap the request in a "generateContentRequest" field and explicitly add the model.
        // The countTokens API requires the model to be specified within generateContentRequest.
        let body = json!({
            "generateContentRequest": {
                "model": self.model.as_str(),
                "contents": request.contents,
                "generationConfig": request.generation_config,
                "safetySettings": request.safety_settings,
                "tools": request.tools,
                "toolConfig": request.tool_config,
                "systemInstruction": request.system_instruction,
                "cachedContent": request.cached_content,
            }
        });
        self.post_json(url, &body).await
    }

    /// Embed content
    #[instrument(skip_all, fields(
        model,
        task.type = request.task_type.as_ref().map(|t| format!("{t:?}")),
        task.title = request.title,
        task.output.dimensionality = request.output_dimensionality,
    ))]
    pub(crate) async fn embed_content(
        &self,
        request: EmbedContentRequest,
    ) -> Result<ContentEmbeddingResponse, Error> {
        let url = self.build_url("embedContent")?;
        self.post_json(url, &request).await
    }

    /// Batch Embed content
    #[instrument(skip_all, fields(batch.size = request.requests.len()))]
    pub(crate) async fn embed_content_batch(
        &self,
        request: BatchEmbedContentsRequest,
    ) -> Result<BatchContentEmbeddingResponse, Error> {
        let url = self.build_url("batchEmbedContents")?;
        self.post_json(url, &request).await
    }

    /// Batch generate content (synchronous API that returns results immediately)
    #[instrument(skip_all, fields(
        batch.display_name = request.batch.display_name,
        batch.size = request.batch.input_config.batch_size(),
    ))]
    pub(crate) async fn batch_generate_content(
        &self,
        request: BatchGenerateContentRequest,
    ) -> Result<BatchGenerateContentResponse, Error> {
        let url = self.build_url("batchGenerateContent")?;
        self.post_json(url, &request).await
    }

    /// Get a batch operation
    #[instrument(skip_all, fields(
        operation.name = name,
    ))]
    pub(crate) async fn get_batch_operation<T: serde::de::DeserializeOwned>(
        &self,
        name: &str,
    ) -> Result<T, Error> {
        let url = self.build_batch_url(name, None)?;
        self.get_json(url).await
    }

    /// List batch operations
    #[instrument(skip_all, fields(
        page.size = page_size,
        page.token.present = page_token.is_some(),
    ))]
    pub(crate) async fn list_batch_operations(
        &self,
        page_size: Option<u32>,
        page_token: Option<String>,
    ) -> Result<ListBatchesResponse, Error> {
        let mut url = self.build_batch_url("batches", None)?;

        if let Some(size) = page_size {
            url.query_pairs_mut()
                .append_pair("pageSize", &size.to_string());
        }
        if let Some(token) = page_token {
            url.query_pairs_mut().append_pair("pageToken", &token);
        }

        self.get_json(url).await
    }

    /// List files
    #[instrument(skip_all, fields(
        page.size = page_size,
        page.token.present = page_token.is_some(),
    ))]
    pub(crate) async fn list_files(
        &self,
        page_size: Option<u32>,
        page_token: Option<String>,
    ) -> Result<ListFilesResponse, Error> {
        let mut url = self.build_files_url(None)?;

        if let Some(size) = page_size {
            url.query_pairs_mut()
                .append_pair("pageSize", &size.to_string());
        }
        if let Some(token) = page_token {
            url.query_pairs_mut().append_pair("pageToken", &token);
        }

        self.get_json(url).await
    }

    /// Cancel a batch operation
    #[instrument(skip_all, fields(
        operation.name = name,
    ))]
    pub(crate) async fn cancel_batch_operation(&self, name: &str) -> Result<(), Error> {
        let url = self.build_batch_url(name, Some("cancel"))?;
        self.perform_request(|c| c.post(url).json(&json!({})), async |_r| Ok(()))
            .await
    }

    /// Delete a batch operation
    #[instrument(skip_all, fields(
        operation.name = name,
    ))]
    pub(crate) async fn delete_batch_operation(&self, name: &str) -> Result<(), Error> {
        let url = self.build_batch_url(name, None)?;
        self.perform_request(|c| c.delete(url), async |_r| Ok(()))
            .await
    }

    async fn create_upload(
        &self,
        bytes: usize,
        display_name: Option<String>,
        mime_type: Mime,
    ) -> Result<Url, Error> {
        let url = self
            .base_url
            .join("/upload/v1beta/files")
            .context(ConstructUrlSnafu {
                suffix: "/upload/v1beta/files".to_string(),
            })?;

        self.perform_request(
            |c| {
                c.post(url)
                    .header("X-Goog-Upload-Protocol", "resumable")
                    .header("X-Goog-Upload-Command", "start")
                    .header("X-Goog-Upload-Content-Length", bytes.to_string())
                    .header("X-Goog-Upload-Header-Content-Type", mime_type.to_string())
                    .json(&json!({"file": {"displayName": display_name}}))
            },
            async |r| {
                r.headers()
                    .get("X-Goog-Upload-URL")
                    .context(MissingResponseHeaderSnafu {
                        header: "X-Goog-Upload-URL",
                    })
                    .and_then(|upload_url| {
                        upload_url
                            .to_str()
                            .map(str::to_string)
                            .map_err(|_| Error::BadResponse {
                                code: 500,
                                description: Some("Missing upload URL in response".to_string()),
                            })
                    })
                    .and_then(|url| Url::parse(&url).context(UrlParseSnafu))
            },
        )
        .await
    }

    /// Upload a file using the resumable upload protocol.
    #[instrument(skip_all, fields(
        file.size = file_bytes.len(),
        mime.type = mime_type.to_string(),
        file.display_name = display_name.as_deref(),
    ))]
    pub(crate) async fn upload_file(
        &self,
        display_name: Option<String>,
        file_bytes: Vec<u8>,
        mime_type: Mime,
    ) -> Result<File, Error> {
        // Step 1: Create resumable upload session
        let upload_url = self
            .create_upload(file_bytes.len(), display_name, mime_type)
            .await?;

        // Step 2: Upload file content
        let upload_response = self
            .http_client
            .post(upload_url.clone())
            .header("X-Goog-Upload-Command", "upload, finalize")
            .header("X-Goog-Upload-Offset", "0")
            .body(file_bytes)
            .send()
            .await
            .map_err(|e| Error::PerformRequest {
                source: e,
                url: upload_url,
            })?;

        let final_response = Self::check_response(upload_response).await?;

        #[derive(serde::Deserialize)]
        struct UploadResponse {
            file: File,
        }

        let upload_response: UploadResponse =
            final_response.json().await.context(DecodeResponseSnafu)?;
        Ok(upload_response.file)
    }

    /// Get a file resource
    #[instrument(skip_all, fields(
        file.name = name,
    ))]
    pub(crate) async fn get_file(&self, name: &str) -> Result<File, Error> {
        let url = self.build_files_url(Some(name))?;
        self.get_json(url).await
    }

    /// Delete a file resource
    #[instrument(skip_all, fields(
        file.name = name,
    ))]
    pub(crate) async fn delete_file(&self, name: &str) -> Result<(), Error> {
        let url = self.build_files_url(Some(name))?;
        self.perform_request(|c| c.delete(url), async |_r| Ok(()))
            .await
    }

    /// Download a file resource
    #[instrument(skip_all, fields(
        file.name = name,
    ))]
    pub(crate) async fn download_file(&self, name: &str) -> Result<Vec<u8>, Error> {
        let mut url = self
            .base_url
            .join(&format!("/download/v1beta/{name}:download"))
            .context(ConstructUrlSnafu {
                suffix: format!("/download/v1beta/{name}:download"),
            })?;
        url.query_pairs_mut().append_pair("alt", "media");

        self.perform_request(
            |c| c.get(url),
            async |r| {
                r.bytes()
                    .await
                    .context(DecodeResponseSnafu)
                    .map(|bytes| bytes.to_vec())
            },
        )
        .await
    }

    /// Create cached content
    pub(crate) async fn create_cached_content(
        &self,
        cached_content: CreateCachedContentRequest,
    ) -> Result<CachedContent, Error> {
        let url = self.build_cache_url(None)?;
        self.post_json(url, &cached_content).await
    }

    /// Get cached content
    pub(crate) async fn get_cached_content(&self, name: &str) -> Result<CachedContent, Error> {
        let url = self.build_cache_url(Some(name))?;
        self.get_json(url).await
    }

    /// Update cached content (typically to update TTL)
    pub(crate) async fn update_cached_content(
        &self,
        name: &str,
        expiration: CacheExpirationRequest,
    ) -> Result<CachedContent, Error> {
        let url = self.build_cache_url(Some(name))?;

        // Create a minimal update payload with just the expiration
        let update_payload = match expiration {
            CacheExpirationRequest::Ttl { ttl } => json!({ "ttl": ttl }),
            CacheExpirationRequest::ExpireTime { expire_time } => {
                json!({ "expireTime": expire_time.format(&time::format_description::well_known::Rfc3339).unwrap() })
            }
        };

        self.perform_request(
            |c| c.patch(url.clone()).json(&update_payload),
            async |r| r.json().await.context(DecodeResponseSnafu),
        )
        .await
    }

    /// Delete cached content
    pub(crate) async fn delete_cached_content(&self, name: &str) -> Result<(), Error> {
        let url = self.build_cache_url(Some(name))?;
        self.perform_request(|c| c.delete(url.clone()), async |_r| Ok(()))
            .await
    }

    /// List cached contents
    pub(crate) async fn list_cached_contents(
        &self,
        page_size: Option<i32>,
        page_token: Option<String>,
    ) -> Result<ListCachedContentsResponse, Error> {
        let mut url = self.build_cache_url(None)?;

        if let Some(size) = page_size {
            url.query_pairs_mut()
                .append_pair("pageSize", &size.to_string());
        }
        if let Some(token) = page_token {
            url.query_pairs_mut().append_pair("pageToken", &token);
        }

        self.get_json(url).await
    }

    /// Build a URL with the given suffix
    #[tracing::instrument(skip(self), ret(level = Level::DEBUG))]
    fn build_url_with_suffix(&self, suffix: &str) -> Result<Url, Error> {
        self.base_url.join(suffix).context(ConstructUrlSnafu {
            suffix: suffix.to_string(),
        })
    }

    /// Build a URL for the API
    #[tracing::instrument(skip(self), ret(level = Level::DEBUG))]
    fn build_url(&self, endpoint: &str) -> Result<Url, Error> {
        let suffix = format!("{}:{endpoint}", self.model);
        self.build_url_with_suffix(&suffix)
    }

    /// Build a URL for a batch operation
    fn build_batch_url(&self, name: &str, action: Option<&str>) -> Result<Url, Error> {
        let suffix = action
            .map(|a| format!("{name}:{a}"))
            .unwrap_or_else(|| name.to_string());
        self.build_url_with_suffix(&suffix)
    }

    /// Build a URL for file operations
    fn build_files_url(&self, name: Option<&str>) -> Result<Url, Error> {
        let suffix = name
            .map(|n| format!("files/{}", n.strip_prefix("files/").unwrap_or(n)))
            .unwrap_or_else(|| "files".to_string());
        self.build_url_with_suffix(&suffix)
    }

    /// Build a URL for cache operations
    fn build_cache_url(&self, name: Option<&str>) -> Result<Url, Error> {
        // Vertex cached contents are location-scoped
        // (`projects/{p}/locations/{l}/cachedContents/{id}`) and Vertex returns
        // full resource names, which resolve against the API root as-is.
        let collection = match &self.vertex {
            Some(location) => format!("{}/cachedContents", location.parent()),
            None => "cachedContents".to_string(),
        };
        let suffix = name
            .map(|n| {
                if n.starts_with("cachedContents/") && self.vertex.is_none() {
                    n.to_string()
                } else if n.starts_with("projects/") {
                    n.to_string()
                } else {
                    let id = n.strip_prefix("cachedContents/").unwrap_or(n);
                    format!("{collection}/{id}")
                }
            })
            .unwrap_or(collection);
        self.build_url_with_suffix(&suffix)
    }

    // File Search Store operations

    #[instrument(skip_all, fields(display_name = request.display_name.as_deref()))]
    pub async fn create_file_search_store(
        &self,
        request: crate::file_search::CreateFileSearchStoreRequest,
    ) -> Result<crate::file_search::FileSearchStore, Error> {
        let url = self.build_url_with_suffix("fileSearchStores")?;
        self.post_json(url, &request).await
    }

    #[instrument(skip_all, fields(store.name = %name))]
    pub async fn get_file_search_store(
        &self,
        name: &str,
    ) -> Result<crate::file_search::FileSearchStore, Error> {
        let url = self.build_url_with_suffix(name)?;
        self.get_json(url).await
    }

    #[instrument(skip_all, fields(
        page.size = page_size,
        page.token.present = page_token.is_some(),
    ))]
    pub async fn list_file_search_stores(
        &self,
        page_size: Option<u32>,
        page_token: Option<&str>,
    ) -> Result<crate::file_search::ListFileSearchStoresResponse, Error> {
        let mut url = self.build_url_with_suffix("fileSearchStores")?;
        if let Some(size) = page_size {
            url.query_pairs_mut()
                .append_pair("pageSize", &size.to_string());
        }
        if let Some(token) = page_token {
            url.query_pairs_mut().append_pair("pageToken", token);
        }
        self.get_json(url).await
    }

    #[instrument(skip_all, fields(store.name = %name, force))]
    pub async fn delete_file_search_store(&self, name: &str, force: bool) -> Result<(), Error> {
        let mut url = self.build_url_with_suffix(name)?;
        if force {
            url.query_pairs_mut().append_pair("force", "true");
        }
        self.perform_request(|c| c.delete(url.clone()), async |_r| Ok(()))
            .await
    }

    // Upload operation (resumable protocol)

    #[instrument(skip_all, fields(
        store.name = %store_name,
        file.size = file_data.len(),
        display_name = display_name.as_deref(),
        mime.type = mime_type.as_ref().map(|m| m.to_string()),
    ))]
    pub async fn upload_to_file_search_store(
        &self,
        store_name: &str,
        file_data: Vec<u8>,
        display_name: Option<String>,
        mime_type: Option<mime::Mime>,
        custom_metadata: Option<Vec<crate::file_search::CustomMetadata>>,
        chunking_config: Option<crate::file_search::ChunkingConfig>,
    ) -> Result<crate::file_search::Operation, Error> {
        use crate::file_search::UploadToFileSearchStoreRequest;

        let metadata_request = UploadToFileSearchStoreRequest {
            display_name,
            custom_metadata,
            chunking_config,
            mime_type: mime_type.clone(),
        };

        let mime = mime_type.unwrap_or(mime::APPLICATION_OCTET_STREAM);

        let init_url = format!("/upload/v1beta/{}:uploadToFileSearchStore", store_name);
        let upload_url = self
            .initiate_resumable_upload(&init_url, file_data.len(), &mime, Some(&metadata_request))
            .await?;

        let operation: crate::file_search::Operation =
            self.upload_file_data(&upload_url, file_data).await?;
        Ok(operation)
    }

    // Import operation

    #[instrument(skip_all, fields(
        store.name = %store_name,
        file.name = %request.file_name,
    ))]
    pub async fn import_file_to_search_store(
        &self,
        store_name: &str,
        request: crate::file_search::ImportFileRequest,
    ) -> Result<crate::file_search::Operation, Error> {
        let url = self.build_url_with_suffix(&format!("{}:importFile", store_name))?;
        self.post_json(url, &request).await
    }

    // Document operations

    #[instrument(skip_all, fields(
        store.name = %store_name,
        document.id = %document_id,
    ))]
    pub async fn get_document(
        &self,
        store_name: &str,
        document_id: &str,
    ) -> Result<crate::file_search::Document, Error> {
        let url =
            self.build_url_with_suffix(&format!("{}/documents/{}", store_name, document_id))?;
        self.get_json(url).await
    }

    #[instrument(skip_all, fields(
        store.name = %store_name,
        page.size = page_size,
        page.token.present = page_token.is_some(),
    ))]
    pub async fn list_documents(
        &self,
        store_name: &str,
        page_size: Option<u32>,
        page_token: Option<&str>,
    ) -> Result<crate::file_search::ListDocumentsResponse, Error> {
        let mut url = self.build_url_with_suffix(&format!("{}/documents", store_name))?;
        if let Some(size) = page_size {
            url.query_pairs_mut()
                .append_pair("pageSize", &size.to_string());
        }
        if let Some(token) = page_token {
            url.query_pairs_mut().append_pair("pageToken", token);
        }
        self.get_json(url).await
    }

    #[instrument(skip_all, fields(
        store.name = %store_name,
        document.id = %document_id,
        force,
    ))]
    pub async fn delete_document(
        &self,
        store_name: &str,
        document_id: &str,
        force: bool,
    ) -> Result<(), Error> {
        let mut url =
            self.build_url_with_suffix(&format!("{}/documents/{}", store_name, document_id))?;
        if force {
            url.query_pairs_mut().append_pair("force", "true");
        }
        self.perform_request(|c| c.delete(url.clone()), async |_r| Ok(()))
            .await
    }

    // Operation operations

    #[instrument(skip_all, fields(operation.name = %name))]
    pub async fn get_operation(&self, name: &str) -> Result<crate::file_search::Operation, Error> {
        let url = self.build_url_with_suffix(name)?;
        self.get_json(url).await
    }

    // Resumable upload helpers

    #[instrument(skip(self, metadata))]
    async fn initiate_resumable_upload<T: Serialize>(
        &self,
        path: &str,
        total_bytes: usize,
        mime_type: &Mime,
        metadata: Option<&T>,
    ) -> Result<String, Error> {
        let url = self.build_url_with_suffix(path)?;

        tracing::debug!("initiating resumable upload to {}", url);

        let mut request = self
            .http_client
            .post(url.clone())
            .header("X-Goog-Upload-Protocol", "resumable")
            .header("X-Goog-Upload-Command", "start")
            .header(
                "X-Goog-Upload-Header-Content-Length",
                total_bytes.to_string(),
            )
            .header("X-Goog-Upload-Header-Content-Type", mime_type.to_string())
            .header("Content-Type", "application/json");

        // Always send metadata as JSON body, even if it's empty
        if let Some(metadata) = metadata {
            request = request.json(metadata);
        } else {
            request = request.body("{}");
        }

        let response = request.send().await.context(PerformRequestNewSnafu)?;

        // Check response status
        let response = Self::check_response(response).await?;

        let upload_url = response
            .headers()
            .get("x-goog-upload-url")
            .and_then(|v| v.to_str().ok())
            .ok_or(Error::MissingResponseHeader {
                header: "x-goog-upload-url".to_string(),
            })?;

        tracing::debug!("received upload url: {}", upload_url);
        Ok(upload_url.to_string())
    }

    #[instrument(skip(self, data), fields(data.len = data.len()))]
    async fn upload_file_data<T: serde::de::DeserializeOwned>(
        &self,
        upload_url: &str,
        data: Vec<u8>,
    ) -> Result<T, Error> {
        tracing::debug!("uploading file data to {}", upload_url);

        let data_len = data.len();
        let response = self
            .http_client
            .post(upload_url)
            .header("Content-Length", data_len.to_string())
            .header("X-Goog-Upload-Offset", "0")
            .header("X-Goog-Upload-Command", "upload, finalize")
            .body(data)
            .send()
            .await
            .context(PerformRequestNewSnafu)?;

        tracing::debug!("upload response status: {}", response.status());
        let response = Self::check_response(response).await?;

        // The finalize response contains the result
        response.json().await.context(DecodeResponseSnafu)
    }
}

/// A builder for the `Gemini` client.
///
/// # Examples
///
/// ## Basic usage
///
/// ```no_run
/// use gemini_rust::{GeminiBuilder, Model};
///
/// # async fn run() -> Result<(), Box<dyn std::error::Error>> {
/// let gemini = GeminiBuilder::new("YOUR_API_KEY")
///     .with_model(Model::Gemini25Pro)
///     .build()?;
/// # Ok(())
/// # }
/// ```
///
/// ## With proxy configuration
///
/// ```no_run
/// use gemini_rust::{GeminiBuilder, Model};
/// use reqwest::{ClientBuilder, Proxy};
///
/// # async fn run() -> Result<(), Box<dyn std::error::Error>> {
/// let proxy = Proxy::https("https://my.proxy")?;
/// let http_client = ClientBuilder::new().proxy(proxy);
///
/// let gemini = GeminiBuilder::new("YOUR_API_KEY")
///     .with_http_client(http_client)
///     .build()?;
/// # Ok(())
/// # }
/// ```
pub struct GeminiBuilder {
    key: String,
    model: Model,
    client_builder: ClientBuilder,
    base_url: Url,
    vertex: Option<(VertexLocation, Arc<dyn TokenProvider>)>,
}

impl GeminiBuilder {
    /// Creates a new `GeminiBuilder` with the given API key.
    pub fn new<K: Into<String>>(key: K) -> Self {
        Self {
            key: key.into(),
            model: Model::default(),
            client_builder: ClientBuilder::default(),
            base_url: DEFAULT_BASE_URL.clone(),
            vertex: None,
        }
    }

    /// A builder for Vertex AI in `location` (`global` or a region), using
    /// `token_provider` for bearer auth. The base URL defaults to the
    /// location's `v1` root; override it with [`Self::with_base_url`] (it must
    /// be the API root, e.g. `https://aiplatform.googleapis.com/v1beta1/`).
    pub fn vertex(location: VertexLocation, token_provider: Arc<dyn TokenProvider>) -> Self {
        Self {
            key: String::new(),
            model: Model::default(),
            client_builder: ClientBuilder::default(),
            base_url: location.default_root("v1"),
            vertex: Some((location, token_provider)),
        }
    }

    /// Sets the model for the client.
    pub fn with_model<M: Into<Model>>(mut self, model: M) -> Self {
        self.model = model.into();
        self
    }

    /// Sets a custom `reqwest::ClientBuilder`.
    pub fn with_http_client(mut self, client_builder: ClientBuilder) -> Self {
        self.client_builder = client_builder;
        self
    }

    /// Sets a custom base URL for the API.
    pub fn with_base_url(mut self, base_url: Url) -> Self {
        self.base_url = base_url;
        self
    }

    /// Builds the `Gemini` client.
    pub fn build(self) -> Result<Gemini, Error> {
        let client = match self.vertex {
            Some((location, provider)) => GeminiClient::vertex(
                self.client_builder,
                self.model,
                self.base_url,
                location,
                provider,
            )?,
            None => GeminiClient::with_base_url(
                self.client_builder,
                self.key,
                self.model,
                self.base_url,
            )?,
        };
        Ok(Gemini {
            client: Arc::new(client),
        })
    }
}

/// Client for the Gemini API
#[derive(Clone)]
pub struct Gemini {
    client: Arc<GeminiClient>,
}

impl Gemini {
    /// Create a new client with the specified API key
    pub fn new<K: AsRef<str>>(api_key: K) -> Result<Self, Error> {
        Self::with_model(api_key, Model::default())
    }

    /// Create a new client for the Gemini Pro model
    pub fn pro<K: AsRef<str>>(api_key: K) -> Result<Self, Error> {
        Self::with_model(api_key, Model::Gemini25Pro)
    }

    /// Create a new client for the Gemini Pro 3 image model
    pub fn pro_image<K: AsRef<str>>(api_key: K) -> Result<Self, Error> {
        Self::with_model(api_key, Model::Gemini3ProImage)
    }

    /// Create a new client with the specified API key and model
    pub fn with_model<K: AsRef<str>, M: Into<Model>>(api_key: K, model: M) -> Result<Self, Error> {
        Self::with_model_and_base_url(api_key, model, DEFAULT_BASE_URL.clone())
    }

    /// Create a new client with custom base URL
    pub fn with_base_url<K: AsRef<str>>(api_key: K, base_url: Url) -> Result<Self, Error> {
        Self::with_model_and_base_url(api_key, Model::default(), base_url)
    }

    /// Create a new client with the specified API key, model, and base URL
    pub fn with_model_and_base_url<K: AsRef<str>, M: Into<Model>>(
        api_key: K,
        model: M,
        base_url: Url,
    ) -> Result<Self, Error> {
        let client =
            GeminiClient::with_base_url(Default::default(), api_key, model.into(), base_url)?;
        Ok(Self {
            client: Arc::new(client),
        })
    }

    /// Start building a content generation request
    pub fn generate_content(&self) -> ContentBuilder {
        ContentBuilder::new(self.client.clone())
    }

    /// Start building a content embedding request
    pub fn embed_content(&self) -> EmbedBuilder {
        EmbedBuilder::new(self.client.clone())
    }

    /// Start building a batch content generation request
    pub fn batch_generate_content(&self) -> BatchBuilder {
        BatchBuilder::new(self.client.clone())
    }

    /// Get a handle to a batch operation by its name.
    pub fn get_batch(&self, name: &str) -> BatchHandle {
        BatchHandle::new(name.to_string(), self.client.clone())
    }

    /// Lists batch operations.
    ///
    /// This method returns a stream that handles pagination automatically.
    pub fn list_batches(
        &self,
        page_size: impl Into<Option<u32>>,
    ) -> impl Stream<Item = Result<BatchOperation, Error>> + Send {
        let client = self.client.clone();
        let page_size = page_size.into();
        async_stream::try_stream! {
            let mut page_token: Option<String> = None;
            loop {
                let response = client
                    .list_batch_operations(page_size, page_token.clone())
                    .await?;

                for operation in response.operations {
                    yield operation;
                }

                if let Some(next_page_token) = response.next_page_token {
                    page_token = Some(next_page_token);
                } else {
                    break;
                }
            }
        }
    }

    /// Create cached content with a fluent API.
    pub fn create_cache(&self) -> CacheBuilder {
        CacheBuilder::new(self.client.clone())
    }

    /// Get a handle to cached content by its name.
    pub fn get_cached_content(&self, name: &str) -> CachedContentHandle {
        CachedContentHandle::new(name.to_string(), self.client.clone())
    }

    /// Lists cached contents.
    ///
    /// This method returns a stream that handles pagination automatically.
    pub fn list_cached_contents(
        &self,
        page_size: impl Into<Option<i32>>,
    ) -> impl Stream<Item = Result<CachedContentSummary, Error>> + Send {
        let client = self.client.clone();
        let page_size = page_size.into();
        async_stream::try_stream! {
            let mut page_token: Option<String> = None;
            loop {
                let response = client
                    .list_cached_contents(page_size, page_token.clone())
                    .await?;

                for cached_content in response.cached_contents {
                    yield cached_content;
                }

                if let Some(next_page_token) = response.next_page_token {
                    page_token = Some(next_page_token);
                } else {
                    break;
                }
            }
        }
    }

    /// Start building a file resource
    pub fn create_file<B: Into<Vec<u8>>>(&self, bytes: B) -> crate::files::builder::FileBuilder {
        crate::files::builder::FileBuilder::new(self.client.clone(), bytes)
    }

    /// Get a handle to a file by its name.
    pub async fn get_file(&self, name: &str) -> Result<FileHandle, Error> {
        let file = self.client.get_file(name).await?;
        Ok(FileHandle::new(self.client.clone(), file))
    }

    /// Lists files.
    ///
    /// This method returns a stream that handles pagination automatically.
    pub fn list_files(
        &self,
        page_size: impl Into<Option<u32>>,
    ) -> impl Stream<Item = Result<FileHandle, Error>> + Send {
        let client = self.client.clone();
        let page_size = page_size.into();
        async_stream::try_stream! {
            let mut page_token: Option<String> = None;
            loop {
                let response = client
                    .list_files(page_size, page_token.clone())
                    .await?;

                for file in response.files {
                    yield FileHandle::new(client.clone(), file);
                }

                if let Some(next_page_token) = response.next_page_token {
                    page_token = Some(next_page_token);
                } else {
                    break;
                }
            }
        }
    }

    /// Start building a file search store
    pub fn create_file_search_store(&self) -> crate::file_search::FileSearchStoreBuilder {
        crate::file_search::FileSearchStoreBuilder {
            client: self.client.clone(),
            display_name: None,
        }
    }

    /// Get a handle to a file search store by its name.
    pub async fn get_file_search_store(
        &self,
        name: &str,
    ) -> Result<crate::file_search::FileSearchStoreHandle, Error> {
        let store = self.client.get_file_search_store(name).await?;
        Ok(crate::file_search::FileSearchStoreHandle::new(
            self.client.clone(),
            store,
        ))
    }

    /// Lists file search stores.
    ///
    /// This method returns a stream that handles pagination automatically.
    pub fn list_file_search_stores(
        &self,
        page_size: impl Into<Option<u32>>,
    ) -> impl Stream<Item = Result<crate::file_search::FileSearchStoreHandle, Error>> + Send {
        let client = self.client.clone();
        let page_size = page_size.into();
        async_stream::try_stream! {
            let mut page_token: Option<String> = None;
            loop {
                let response = client
                    .list_file_search_stores(page_size, page_token.as_deref())
                    .await?;

                for store in response.file_search_stores {
                    yield crate::file_search::FileSearchStoreHandle::new(client.clone(), store);
                }

                if let Some(next_page_token) = response.next_page_token {
                    page_token = Some(next_page_token);
                } else {
                    break;
                }
            }
        }
    }
}

#[cfg(test)]
mod vertex_tests {
    use super::*;

    #[derive(Debug)]
    struct FixedToken;

    #[async_trait::async_trait]
    impl TokenProvider for FixedToken {
        async fn token(&self) -> Result<String, String> {
            Ok("t".to_string())
        }
    }

    fn location() -> VertexLocation {
        VertexLocation { project: "p".into(), location: "global".into() }
    }

    fn vertex_client(model: &str) -> GeminiClient {
        let loc = location();
        GeminiClient::vertex(
            ClientBuilder::default(),
            Model::Custom(model.to_string()),
            loc.default_root("v1"),
            loc,
            Arc::new(FixedToken),
        )
        .unwrap()
    }

    #[test]
    fn model_spellings_resolve_to_one_vertex_resource() {
        let loc = location();
        let full = "projects/p/locations/global/publishers/google/models/gemini-x";
        for m in ["gemini-x", "models/gemini-x", "publishers/google/models/gemini-x", full] {
            assert_eq!(loc.model_resource(m), full, "{m}");
        }
    }

    #[test]
    fn regional_and_global_roots() {
        assert_eq!(location().default_root("v1").as_str(), "https://aiplatform.googleapis.com/v1/");
        let regional = VertexLocation { project: "p".into(), location: "us-central1".into() };
        assert_eq!(
            regional.default_root("v1beta1").as_str(),
            "https://us-central1-aiplatform.googleapis.com/v1beta1/"
        );
    }

    #[test]
    fn vertex_generate_url_uses_the_full_model_path() {
        let c = vertex_client("models/gemini-x");
        assert_eq!(
            c.build_url("generateContent").unwrap().as_str(),
            "https://aiplatform.googleapis.com/v1/projects/p/locations/global/publishers/google/models/gemini-x:generateContent"
        );
    }

    #[test]
    fn vertex_cache_urls_are_location_scoped() {
        let c = vertex_client("gemini-x");
        let root = "https://aiplatform.googleapis.com/v1/projects/p/locations/global/cachedContents";
        assert_eq!(c.build_cache_url(None).unwrap().as_str(), root);
        assert_eq!(c.build_cache_url(Some("abc")).unwrap().as_str(), format!("{root}/abc"));
        assert_eq!(c.build_cache_url(Some("cachedContents/abc")).unwrap().as_str(), format!("{root}/abc"));
        // Vertex returns names under the project NUMBER; they are used as-is.
        assert_eq!(
            c.build_cache_url(Some("projects/123/locations/global/cachedContents/abc")).unwrap().as_str(),
            "https://aiplatform.googleapis.com/v1/projects/123/locations/global/cachedContents/abc"
        );
    }

    fn request_with_tier(tier: Option<&str>) -> GenerateContentRequest {
        let mut request: GenerateContentRequest =
            serde_json::from_value(serde_json::json!({"contents": []})).unwrap();
        request.service_tier = tier.map(str::to_string);
        request
    }

    #[test]
    fn vertex_moves_flex_from_the_body_into_headers() {
        let c = vertex_client("gemini-x");
        let mut flex = request_with_tier(Some("flex"));
        let headers = c.vertex_tier_headers(&mut flex);
        assert!(headers.contains(&("X-Vertex-AI-LLM-Shared-Request-Type", "flex")));
        assert!(headers.contains(&("X-Vertex-AI-LLM-Request-Type", "shared")));
        assert_eq!(flex.service_tier, None, "Vertex does not define a serviceTier body field");
        let mut standard = request_with_tier(None);
        assert!(c.vertex_tier_headers(&mut standard).is_empty());
    }

    #[test]
    fn gemini_api_keeps_flex_in_the_body() {
        let c = GeminiClient::with_base_url(ClientBuilder::default(), "k", Model::Custom("models/x".into()), DEFAULT_BASE_URL.clone()).unwrap();
        let mut flex = request_with_tier(Some("flex"));
        assert!(c.vertex_tier_headers(&mut flex).is_empty());
        assert_eq!(flex.service_tier.as_deref(), Some("flex"));
    }

    #[test]
    fn vertex_traffic_type_becomes_the_served_tier() {
        let mut usage: crate::UsageMetadata =
            serde_json::from_value(serde_json::json!({"trafficType": "ON_DEMAND_FLEX"})).unwrap();
        usage.tier_from_traffic_type();
        assert_eq!(usage.service_tier.as_deref(), Some("flex"));
        let mut usage: crate::UsageMetadata =
            serde_json::from_value(serde_json::json!({"trafficType": "ON_DEMAND"})).unwrap();
        usage.tier_from_traffic_type();
        assert_eq!(usage.service_tier.as_deref(), Some("standard"));
        // A tier the response reported itself wins.
        let mut usage: crate::UsageMetadata =
            serde_json::from_value(serde_json::json!({"serviceTier": "flex", "trafficType": "ON_DEMAND"})).unwrap();
        usage.tier_from_traffic_type();
        assert_eq!(usage.service_tier.as_deref(), Some("flex"));
    }

    #[test]
    fn gemini_api_cache_urls_are_unchanged() {
        let c = GeminiClient::with_base_url(ClientBuilder::default(), "k", Model::Custom("models/x".into()), DEFAULT_BASE_URL.clone()).unwrap();
        assert_eq!(c.build_cache_url(Some("abc")).unwrap().as_str(), "https://generativelanguage.googleapis.com/v1beta/cachedContents/abc");
        assert_eq!(c.build_cache_url(Some("cachedContents/abc")).unwrap().as_str(), "https://generativelanguage.googleapis.com/v1beta/cachedContents/abc");
        assert!(c.vertex_location().is_none());
    }
}
