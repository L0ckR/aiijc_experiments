"""Resolve existing assignment proxy in memory; no SDK/state mutation or secrets in output."""
import logging
from urllib.parse import urljoin

class FreshProxy:
    __slots__=('_url','_token')
    def __init__(self,url,token):self._url=url;self._token=token
    @property
    def url(self):return self._url
    @property
    def token(self):return self._token
    def __repr__(self):return '<FreshProxy credentials redacted>'

class FreshProxyError(RuntimeError):
    """Only fixed nonsecret classification codes are exposed."""


def _read_only_client(state_obj):
    from colab_cli.auth import AuthProvider,TOKEN_CONFIG_PATH,PUBLIC_SCOPES
    from colab_cli.client import Client,Prod
    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import AuthorizedSession
    if state_obj.auth_provider != AuthProvider.OAUTH2:raise FreshProxyError('readonly_cached_oauth_required')
    # Standard credential loader only reads; no CLI get_credentials/consent/save path.
    creds=Credentials.from_authorized_user_file(TOKEN_CONFIG_PATH,PUBLIC_SCOPES)
    return Client(Prod(),AuthorizedSession(creds,refresh_timeout=15,max_refresh_attempts=1))


def resolve_fresh_proxy(session_name,state_obj=None):
    """One bounded authenticated assignments GET; return proxy + safe diagnostics.

    Uses existing authentication only. No assign/unassign, kernel endpoint,
    local session save/prune, URL/token serialization, or installed SDK patch.
    """
    owned_client=None
    previous_disable=logging.root.manager.disable
    logging.disable(logging.CRITICAL)  # SDK debug logs include response tokens.
    try:
        if state_obj is None:
            from colab_cli.common import state
            state_obj=state
        saved=state_obj.store.get(session_name)
        if saved is None:raise FreshProxyError('local_handle_absent')
        from colab_cli.client import ListedAssignments,TUN_ENDPOINT
        if hasattr(state_obj,'_client'):
            client=state_obj._client
            if client is None:
                client=_read_only_client(state_obj);owned_client=client
        else:client=state_obj.client
        response=client._issue_request(urljoin(client.colab_domain,f'{TUN_ENDPOINT}/assignments'),
                                       schema=ListedAssignments,timeout=(5,15))
        matches=[a for a in response.assignments if a.endpoint==saved.endpoint]
        if not matches:raise FreshProxyError('endpoint_absent_from_successful_listing')
        if len(matches)!=1:raise FreshProxyError('ambiguous_endpoint')
        assignment=matches[0];info=assignment.runtime_proxy_info
        if not info.url or not info.token:raise FreshProxyError('proxy_missing')
        if info.token_expires_in_seconds<=0:raise FreshProxyError('proxy_expired')
        diagnostics={'session':session_name,'server_assignments':len(response.assignments),'same_endpoint':True,
                     'accelerator':assignment.accelerator.value,'variant':assignment.variant.name,
                     'proxy_url_matches_saved':info.url==saved.url,'proxy_token_matches_saved':info.token==saved.token,
                     'proxy_expires_in_seconds':info.token_expires_in_seconds,'creation_metadata_available':False}
        return FreshProxy(info.url,info.token),diagnostics
    except FreshProxyError:raise
    except SystemExit:raise FreshProxyError('existing_auth_unavailable') from None
    except Exception as error:
        # Never stringify the exception, its request/response, or endpoint URL.
        from requests import Timeout,ConnectionError
        code='assignments_timeout' if isinstance(error,Timeout) else 'assignments_connection_error' if isinstance(error,ConnectionError) else 'assignments_request_failed'
        raise FreshProxyError(code) from None
    finally:
        if owned_client is not None and hasattr(owned_client,'session'):owned_client.session.close()
        logging.disable(previous_disable)
